/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/optimization/material_parameter_optimization.h>
#include <aspect/adjoint/optimization/material_parameter_control.h>
#include <aspect/adjoint/optimization/optimization_parameters.h>
#include <aspect/adjoint/core/manager.h>
#include <ROL_StdVector.hpp>
#include <ROL_Bounds.hpp>
#include <ROL_TypeB_LinMoreAlgorithm.hpp>
#include <ROL_lBFGS.hpp>
#include <cmath>
#include <algorithm>
#include <limits>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>

namespace aspect
{
  namespace Adjoint
  {
    namespace
    {
      std::vector<double> parameter_list(const std::string &text)
      {
        std::vector<double> result;
        for (const auto &item : Utilities::split_string_list(text))
          {
            std::size_t end=0;
            const double value=std::stod(item,&end);
            AssertThrow(end==item.size() && std::isfinite(value),ExcMessage("Material parameter lists must be finite numbers."));
            result.push_back(value);
          }
        return result;
      }

      const std::vector<double> &coordinates(const ROL::Vector<double> &x)
      {
        const auto *v=dynamic_cast<const ROL::StdVector<double> *>(&x);
        AssertThrow(v!=nullptr,ExcMessage("Material optimization requires Euclidean parameter vectors."));
        return *v->getVector();
      }

      void write_header(std::ostream &out,const unsigned int size,const bool accepted)
      {
        out<<(accepted ? "iteration,event":"evaluation")<<",loss,euclidean_gradient_norm";
        for(unsigned int i=0;i<size;++i)out<<",parameter_"<<i;
        for(unsigned int i=0;i<size;++i)out<<",gradient_"<<i;
        out<<'\n'<<std::setprecision(17);
      }

      void write_point(std::ostream &out,const double value,const std::vector<double> &x,const std::vector<double> &g)
      {
        double norm=0;for(const double v:g)norm=std::hypot(norm,v);
        out<<','<<value<<','<<norm;
        for(const double v:x)out<<','<<v;
        for(const double v:g)out<<','<<v;
        out<<'\n';out.flush();
        AssertThrow(out.good(),ExcMessage("Cannot write material optimization journal."));
      }

      /** Exact-coordinate one-point cache. Both value and gradient are computed
       * by one canonical forward/reverse transaction. No cached Simulator state
       * is reused after a trial/revert; only owned scalars/parameter duals live
       * here. A final fresh transaction installs the final accepted state. */
      template<int dim> class MaterialObjective : public ROL::Objective<double>
      {
        public:
          MaterialObjective(Manager<dim> &manager,std::ostream &evaluations,std::ostream &accepted)
            :manager(manager),evaluations(evaluations),accepted(accepted) {}
          void ensure(const ROL::Vector<double> &x)
          {
            const auto &m=coordinates(x);
            if(valid && m==cached){++cache_hits;return;}
            valid=false;
            const auto result=manager.evaluate_native_material_parameters(m);
            cached=m;value_cache=result.first;gradient_cache=result.second;valid=true;
            evaluations<<evaluations_count++;write_point(evaluations,value_cache,cached,gradient_cache);
          }
          double value(const ROL::Vector<double> &x,double &) override
          {ensure(x);return value_cache;}
          void gradient(ROL::Vector<double> &g,const ROL::Vector<double> &x,double &) override
          {
            ensure(x);auto *v=dynamic_cast<ROL::StdVector<double> *>(&g);
            AssertThrow(v && v->dimension()==static_cast<int>(gradient_cache.size()),ExcMessage("Material ROL gradient dimension mismatch."));
            *v->getVector()=gradient_cache;
          }
          void update(const ROL::Vector<double> &x,ROL::UpdateType type,int iteration=-1) override
          {
            if(type==ROL::UpdateType::Initial || type==ROL::UpdateType::Accept)
              {
                ensure(x);accepted<<iteration<<','<<(type==ROL::UpdateType::Initial ? "initial":"accept");
                write_point(accepted,value_cache,cached,gradient_cache);
              }
          }
          void update(const ROL::Vector<double> &,bool,int) override {}
          void hessVec(ROL::Vector<double> &,const ROL::Vector<double> &,const ROL::Vector<double> &,double &) override
          {AssertThrow(false,ExcMessage("Material optimization provides first derivatives only; use the configured L-BFGS Hessian."));}
          void invHessVec(ROL::Vector<double> &,const ROL::Vector<double> &,const ROL::Vector<double> &,double &) override
          {AssertThrow(false,ExcMessage("Material optimization does not provide inverse Hessians."));}
          unsigned int evaluations_count=0,cache_hits=0;
          double value_cache=0;
          std::vector<double> gradient_cache;
        private:
          Manager<dim> &manager;
          std::ostream &evaluations,&accepted;
          bool valid=false;
          std::vector<double> cached;
      };
    }

    template<int dim> void MaterialParameterOptimization<dim>::declare_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Adjoint");prm.enter_subsection("Material optimization");
      prm.declare_entry("Newton transpose solver","dense",
                        Patterns::Selection("dense|sparse direct|fgmres lower|fgmres upper"),
                        "Visco Plastic adjoint. MPI requires FGMRES. Dense LAPACK reference, sparse UMFPACK or "
                        "FGMRES with lower or upper triangular block preconditioning.");
      prm.declare_entry("Visco Plastic controls","",Patterns::Anything(),
                        "Opt into instantaneous Newton control. Comma-separated composition:parameter "
                        "pairs, e.g. background:diff_A, layer:C. Parameters are C, log_C (log ratio to positive input cohesion), phi, diff_A, diff_E, "
                        "diff_V, disl_A, disl_E, disl_V. See stage6 for coordinate scales.");
      prm.declare_entry("VP control penalty","0",Patterns::Double(0),
                        "Add half this coefficient times the squared Euclidean norm of the Visco Plastic "
                        "control offsets, centered on the unperturbed input model. Zero disables the penalty.");
      prm.declare_entry("Mode","disabled",Patterns::Selection("disabled|evaluate|optimize"),
                        "Euclidean material evaluation and ROL optimization for serial native conservative or explicit Visco Plastic controls.");
      prm.declare_entry("Initial parameters","",Patterns::Anything(),"Finite comma-separated coordinates; empty uses the material provider's initial parameters.");
      prm.declare_entry("Lower bounds","-0.3",Patterns::Anything(),"One finite bound broadcast to all parameters, or one per coordinate.");
      prm.declare_entry("Upper bounds","0.3",Patterns::Anything());
      prm.declare_entry("Maximum iterations","50",Patterns::Integer(0));
      prm.declare_entry("Gradient tolerance","1e-10",Patterns::Double(0));
      prm.declare_entry("Step tolerance","1e-14",Patterns::Double(0));
      prm.declare_entry("Initial trust-region radius","0.1",Patterns::Double(0));
      prm.declare_entry("L-BFGS history size","5",Patterns::Integer(1));
      prm.leave_subsection();prm.leave_subsection();
    }

    template<int dim> void MaterialParameterOptimization<dim>::parse_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Adjoint");prm.enter_subsection("Material optimization");
      newton_transpose_solver=prm.get("Newton transpose solver");
      rheology_controls=Utilities::split_string_list(prm.get("Visco Plastic controls"));
      AssertThrow(newton_transpose_solver=="dense" || !rheology_controls.empty(),
                  ExcMessage("Sparse Newton transpose requires Visco Plastic controls."));
      vp_control_penalty=prm.get_double("VP control penalty");
      AssertThrow(std::isfinite(vp_control_penalty) && (vp_control_penalty==0. || !rheology_controls.empty()),
                  ExcMessage("VP control penalty requires finite weight and Visco Plastic controls."));
      mode=prm.get("Mode");initial=parameter_list(prm.get("Initial parameters"));
      lower=parameter_list(prm.get("Lower bounds"));upper=parameter_list(prm.get("Upper bounds"));
      maximum_iterations=prm.get_integer("Maximum iterations");history_size=prm.get_integer("L-BFGS history size");
      gradient_tolerance=prm.get_double("Gradient tolerance");step_tolerance=prm.get_double("Step tolerance");initial_radius=prm.get_double("Initial trust-region radius");
      prm.leave_subsection();prm.leave_subsection();
      AssertThrow(std::isfinite(gradient_tolerance) && std::isfinite(step_tolerance) && std::isfinite(initial_radius),ExcMessage("Material optimization tolerances and radius must be finite."));
      validate_bound_constrained_optimization_parameters(history_size,gradient_tolerance,step_tolerance,initial_radius,0,1);
      AssertThrow(!lower.empty() && !upper.empty(),ExcMessage("Material optimization bounds must not be empty."));
    }

    template<int dim> bool MaterialParameterOptimization<dim>::enabled() const {return mode!="disabled";}

    template<int dim> void MaterialParameterOptimization<dim>::run(Manager<dim> &manager) const
    {
      const auto comm=this->get_mpi_communicator();
      const bool writer=Utilities::MPI::this_mpi_process(comm)==0;
      AssertThrow(enabled() && (Utilities::MPI::n_mpi_processes(comm)==1 ||
                  (!rheology_controls.empty() && (newton_transpose_solver=="fgmres lower" ||
                                                 newton_transpose_solver=="fgmres upper"))),
                  ExcMessage("MPI material optimization requires Visco Plastic controls and FGMRES."));
      const auto *control=dynamic_cast<const MaterialParameterControl<dim> *>(&this->get_material_model());
      const bool nonlinear = !rheology_controls.empty();
      AssertThrow(nonlinear || control!=nullptr,ExcMessage("Material model lacks MaterialParameterControl capability."));
      const auto names = nonlinear ? rheology_controls : control->parameter_names();
      const auto base = nonlinear ? std::vector<double>(names.size(),0.) : control->parameters();
      auto m=initial.empty() ? base:initial;
      AssertThrow(!m.empty() && m.size()==base.size() && names.size()==m.size()
                  && std::set<std::string>(names.begin(),names.end()).size()==names.size(),ExcMessage("Material parameter names or dimension are invalid."));
      auto lo=lower,hi=upper;
      if(lo.size()==1)lo.resize(m.size(),lo[0]);
      if(hi.size()==1)hi.resize(m.size(),hi[0]);
      AssertThrow(lo.size()==m.size() && hi.size()==m.size(),ExcMessage("Material bound dimension mismatch."));
      for(unsigned int i=0;i<m.size();++i)
        AssertThrow(std::isfinite(m[i]) && lo[i]<=m[i] && m[i]<=hi[i] && !names[i].empty()
                    && names[i].find_first_of("\n\r")==std::string::npos,ExcMessage("Initial material parameters violate finite bounds or names are invalid."));
      const auto folder=this->get_output_directory();
      // ROL coordinates are replicated. Only rank zero owns the journals.
      std::ofstream eval_file,accept_file,label_file;
      struct Discard : std::streambuf
      {
        int_type overflow(int_type c) override {return traits_type::not_eof(c);}
      } buffer;
      std::ostream sink(&buffer);
      if (writer)
        {
          eval_file.open(folder+"material_evaluations.csv");
          accept_file.open(folder+"material_accepted.csv");
          label_file.open(folder+"material_parameter_names.txt");
        }
      AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(!writer || (eval_file && accept_file && label_file)),comm),
                  ExcMessage("Cannot open material optimization journals."));
      std::ostream &evaluations=writer ? static_cast<std::ostream &>(eval_file) : sink;
      std::ostream &accepted=writer ? static_cast<std::ostream &>(accept_file) : sink;
      std::ostream &labels=writer ? static_cast<std::ostream &>(label_file) : sink;
      write_header(evaluations,m.size(),false);write_header(accepted,m.size(),true);
      for(unsigned int i=0;i<names.size();++i)labels<<i<<'\t'<<names[i]<<'\n';
      MaterialObjective<dim> objective(manager,evaluations,accepted);
      ROL::StdVector<double> x(ROL::makePtr<std::vector<double>>(m)),g(static_cast<int>(m.size()));
      int iterations=0,status=0;
      double optimizer_value=0,projected_norm=0;
      if(mode=="optimize")
        {
          auto lower_vector=ROL::makePtr<ROL::StdVector<double>>(ROL::makePtr<std::vector<double>>(lo));
          auto upper_vector=ROL::makePtr<ROL::StdVector<double>>(ROL::makePtr<std::vector<double>>(hi));
          ROL::Bounds<double> bounds(lower_vector,upper_vector);
          ROL::ParameterList parameters;
          parameters.sublist("Status Test").set("Iteration Limit",static_cast<int>(maximum_iterations));
          parameters.sublist("Status Test").set("Gradient Tolerance",gradient_tolerance);
          parameters.sublist("Status Test").set("Step Tolerance",step_tolerance);
          parameters.sublist("Step").sublist("Trust Region").set("Initial Radius",initial_radius);
          parameters.sublist("General").sublist("Secant").set("Use as Hessian",true);
          parameters.sublist("General").sublist("Secant").set("Use as Preconditioner",false);
          auto lbfgs=ROL::makePtr<ROL::lBFGS<double>>(history_size,true,1.0);
          ROL::Ptr<ROL::Secant<double>> secant=lbfgs;
          ROL::TypeB::LinMoreAlgorithm<double> algorithm(parameters,secant);
          std::ostringstream log;algorithm.run(x,g,objective,bounds,log);
          if (writer)
            std::ofstream(folder+"material_rol.log")<<log.str();
          const auto state=algorithm.getState();iterations=state->iter;status=static_cast<int>(state->statusFlag);
          optimizer_value=state->value;projected_norm=state->gnorm;
        }
      else
        {
          double tolerance=0;optimizer_value=objective.value(x,tolerance);
        }
      // Do not export the final trial cache as an accepted physical state.
      // Reassemble from the canonical initial state and commit fresh outputs.
      objective.ensure(x);
      const auto final=manager.evaluate_native_material_parameters(coordinates(x),true);
      double gradient_difference=0;
      for(unsigned int i=0;i<final.second.size();++i)
        gradient_difference=std::max(gradient_difference,std::abs(final.second[i]-objective.gradient_cache[i]));
      AssertThrow(gradient_difference<=128*std::numeric_limits<double>::epsilon(),
                  ExcMessage("Final fresh material gradient differs from cached parameter dual."));
      const double difference=std::abs(final.first-optimizer_value);
      AssertThrow(difference<=128*std::numeric_limits<double>::epsilon()*std::max(1.0,std::abs(final.first)),
                  ExcMessage("Final fresh material objective differs from optimizer value."));
      std::ofstream summary;
      if (writer)
        summary.open(folder+"material_optimization.csv");
      AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(!writer || summary.good()),comm),ExcMessage("Cannot write material optimization summary."));
      if (!writer)
        return;
      summary<<"mode,iterations,rol_status,projected_gradient_norm,callback_evaluations,cache_hits,fresh_value_difference,fresh_gradient_difference,loss,euclidean_gradient_norm";
      for(unsigned int i=0;i<m.size();++i)summary<<",parameter_"<<i;
      for(unsigned int i=0;i<m.size();++i)summary<<",gradient_"<<i;
      summary<<'\n'<<std::setprecision(17)<<mode<<','<<iterations<<','<<status<<','<<projected_norm<<','<<objective.evaluations_count<<','<<objective.cache_hits<<','<<difference<<','<<gradient_difference;
      write_point(summary,final.first,coordinates(x),final.second);
      this->get_pcout()<<"ASPECT_MATERIAL_"<<mode<<" iterations="<<iterations<<" evaluations="<<objective.evaluations_count
                       <<" value="<<final.first<<" fresh_difference="<<difference<<std::endl;
    }
  }
#define INSTANTIATE(dim) template class Adjoint::MaterialParameterOptimization<dim>;
  ASPECT_INSTANTIATE(INSTANTIATE)
#undef INSTANTIATE
}

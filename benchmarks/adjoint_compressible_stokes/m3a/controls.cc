/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/material_model/simple.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator.h>
#include <aspect/adjoint/core/manager.h>
#include <aspect/adjoint/objective/velocity_misfit.h>
#include <aspect/adjoint/operators/conservative_stokes_controls.h>
#include <aspect/adjoint/operators/stokes_adjoint_solver.h>
#include <fstream>
#include <iomanip>
#include <cstdlib>
namespace
{
  double setting(const char *name,double fallback)
  {
    const auto v=std::getenv(name);
    return v ? std::stod(v) : fallback;
  }
  std::string choice(const char *name,const std::string &fallback)
  {
    const auto v=std::getenv(name);
    return v ? v : fallback;
  }
  template<int dim> double direction(const dealii::Point<dim> &p)
  {
    const unsigned int n=static_cast<unsigned int>(setting("M3A_N",4));
    unsigned int id=0,stride=1;
    bool interior=true;
    for (unsigned int d=0; d<dim; ++d)
      {
        const auto i=std::min(n-1,static_cast<unsigned int>(std::floor(n*p[d])));
        id+=stride*i;
        stride*=n;
        interior &= i>0 && i<n-1;
      }
    const auto mode=choice("M3A_DIRECTION","random");
    if (mode=="boundary")return id==0 ? 1 : 0;
    if (mode=="interior")
      {
        unsigned int selected=0;
        stride=1;
        for (unsigned int d=0; d<dim; ++d)
          {
            selected+=stride*(n/2);
            stride*=n;
          }
        return id==selected ? 1 : 0;
      }
    if (mode=="mixed")return (interior ? .7 : -.3)+.2*std::cos(id+.4);
    return std::sin(12.9898*(id+1))*.6+.2*std::cos(7.7*(id+1));
  }
  template<int dim> class ControlMaterial : public aspect::MaterialModel::Simple<dim>
  {
    public:
      bool is_compressible() const override
      {
        return true;
      }
      void evaluate(const aspect::MaterialModel::MaterialModelInputs<dim> &in,aspect::MaterialModel::MaterialModelOutputs<dim> &out) const override
      {
        aspect::MaterialModel::Simple<dim>::evaluate(in,out);
        const auto type=choice("M3A_CONTROL","eta");
        const auto epsilon=setting("M3A_EPSILON",0);
        for (unsigned int q=0; q<in.n_evaluation_points(); ++q)
          {
            const auto &p=in.position[q];
            const double pi=dealii::numbers::PI;
            double mod=1;
            if constexpr(dim==3)mod=1+.2*std::sin(2*pi*p[1]);
            const double eta=1+.2*std::cos(2*pi*p[0])*std::sin(pi*p[dim-1])*mod;
            const double rho=2+.1*(std::sin(2*pi*p[0])+.7*std::cos(2*pi*p[0]))*std::sin(pi*p[dim-1])*mod;
            const auto delta=epsilon*direction(p);
            out.viscosities[q]=type=="eta" ? eta+delta : (type=="log eta" ? eta*std::exp(delta) : eta);
            out.densities[q]=rho+(type=="rho" ? delta : 0);
            out.compressibilities[q]=0;
            AssertThrow(out.viscosities[q]>0 && out.densities[q]>0,dealii::ExcMessage("Test perturbation violates positive coefficients."));
          }
      }
  };
  ASPECT_REGISTER_MATERIAL_MODEL(ControlMaterial,"conservative P0 controls","Independent physical P0 controls for M3a reduced derivatives.")
  template<int dim> class Check : public aspect::Postprocess::Interface<dim>,public aspect::SimulatorAccess<dim>
  {
    public:
      void parse_parameters(dealii::ParameterHandler &prm) override
      {
        objective.parse_parameters(prm);
      }
      void initialize() override
      {
        objective.initialize_simulator(this->get_simulator());
        objective.initialize();
      }
      std::pair<std::string,std::string> execute(dealii::TableHandler &) override
      {
        namespace LA=aspect::LinearAlgebra;
        using namespace dealii;
        using namespace aspect::Adjoint;
        const auto comm=this->get_mpi_communicator();
        LA::BlockVector rhs(this->introspection().index_sets.system_partitioning,comm),psi;
        rhs=0;
        objective.assemble_adjoint_right_hand_side(rhs);
        StokesAdjointSolver<dim> solver(const_cast<aspect::Simulator<dim>&>(this->get_simulator()));
        const auto report=solver.solve_conservative_transpose(rhs,solver.pressure_mean_functional(),psi,1e-12);
        const auto dual=ConservativeStokesControls<dim>(this->get_simulator()).evaluate(psi);
        std::vector<double> reduced(3),riesz(3);
        double repository_error=0;
        const auto &repository=this->get_adjoint_manager().get_kernels();
        const auto rank=Utilities::MPI::this_mpi_process(comm);
        std::ofstream cells(this->get_output_directory()+"controls-rank"+std::to_string(rank)+".csv");
        cells<<std::setprecision(17)<<"cell_id,volume,direction,eta_dual,log_eta_dual,rho_dual\n";
        for (const auto &cell : this->get_dof_handler().active_cell_iterators())if (cell->is_locally_owned())
            {
              const auto e=cell->active_cell_index();
              const double h=direction(cell->center());
              const std::vector<double> values= {dual.additive_viscosity[e],dual.log_viscosity[e],dual.buoyancy_density[e]};
              cells<<cell->id().to_string()<<","<<dual.volumes[e]<<","<<h;
              for (unsigned int k=0; k<3; ++k)
                {
                  reduced[k]+=h*values[k];
                  riesz[k]+=h*(values[k]/dual.volumes[e])*dual.volumes[e];
                  cells<<","<<values[k];
                }
              cells<<"\n";
              for (const auto &entry : repository.contributions())
                {
                  const double expected=entry.first.property==PhysicalProperty::density ? values[2] : values[0];
                  repository_error=std::max(repository_error,std::abs(entry.second[e]*dual.volumes[e]-expected));
                }
            }
        for (unsigned int k=0; k<3; ++k)
          {
            reduced[k]=Utilities::MPI::sum(reduced[k],comm);
            riesz[k]=Utilities::MPI::sum(riesz[k],comm);
          }
        repository_error=Utilities::MPI::max(repository_error,comm);
        AssertThrow(repository.n_contributions()==2 && repository_error<1e-10,ExcMessage("Production additive kernels disagree with independent control API."));
        const double value=objective.evaluate();
        const auto production=this->get_adjoint_manager().get_objective_values();
        AssertThrow(production.count("velocity misfit") && std::abs(production.at("velocity misfit")-value)<1e-14,ExcMessage("Production objective differs from direct evaluation."));
        if (rank==0)
          {
            std::ofstream out(this->get_output_directory()+"m3a.json");
            out<<std::setprecision(17)<<"{\"objective\":"<<value<<",\"eta\":"<<reduced[0]<<",\"log eta\":"<<reduced[1]<<",\"rho\":"<<reduced[2]
               <<",\"riesz_error\":"<<std::max({std::abs(reduced[0]-riesz[0]),std::abs(reduced[1]-riesz[1]),std::abs(reduced[2]-riesz[2])})
               <<",\"repository_error\":"<<repository_error<<",\"pressure_scale\":"<<solver.assembled_linearization().pressure_scaling
               <<",\"transpose_true_residual\":"<<report.true_residual<<",\"transpose_tolerance\":"<<report.requested_tolerance<<"}\n";
          }
        return {"Conservative P0 derivative audit",std::to_string(value)};
      }
    private:
      aspect::Adjoint::VelocityMisfit<dim> objective;
  };
  ASPECT_REGISTER_POSTPROCESSOR(Check,"conservative P0 derivative checks","M3a independent physical-control audit.")
  template<int dim> void connect(aspect::SimulatorSignals<dim> &signals)
  {
    dealii::deal_II_exceptions::suppress_stacktrace_in_exceptions();
    signals.modify_pressure_scaling.connect([](double original,double,double)
    {
      return setting("M3A_SCALING",original);
    });
  }
  ASPECT_REGISTER_SIGNALS_CONNECTOR(connect<2>,connect<3>)
}

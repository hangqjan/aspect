/*
  Copyright (C) 2026 by the ASPECT authors.
  This file is part of ASPECT and is licensed under the GNU GPL version 2 or later.
*/

#include <aspect/adjoint/operators/stokes_adjoint_solver.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator.h>
#include <aspect/simulator/assemblers/stokes.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>

namespace
{
  bool conservative()
  {
    const auto value=std::getenv("M2C_CONTINUITY");
    return value && std::string(value)=="conservative";
  }

  double scale()
  {
    const auto value=std::getenv("M2A_SCALING");
    return value ? std::stod(value) : 2.3;
  }

  /**
   * EXPERIMENTAL TEST OPERATOR. Replace the normalized strong continuity
   * block by D_ij = s_p int rho0 grad(q_i).phi_j. This changes the discrete
   * forward model; it is deliberately not a registered adjoint adapter or
   * production parameter option. Closed homogeneous velocity BCs only.
   */
  template <int dim>
  class ConservativeAdjustment : public aspect::Assemblers::Interface<dim>, public aspect::SimulatorAccess<dim>
  {
    public:
      void execute(aspect::internal::Assembly::Scratch::ScratchBase<dim> &base,
                   aspect::internal::Assembly::CopyData::CopyDataBase<dim> &copy) const override
      {
        using namespace dealii;
        auto &scratch=dynamic_cast<aspect::internal::Assembly::Scratch::StokesSystem<dim>&>(base);
        auto &data=dynamic_cast<aspect::internal::Assembly::CopyData::StokesSystem<dim>&>(copy);
        if (!scratch.rebuild_stokes_matrix)
          return;
        const auto &intro=this->introspection();
        const auto &values=scratch.finite_element_values;
        std::vector<unsigned int> local;
        for (unsigned int i=0; i<this->get_fe().dofs_per_cell; ++i)
          if (intro.is_stokes_component(this->get_fe().system_to_component_index(i).first))
            local.push_back(i);
        for (unsigned int q=0; q<values.n_quadrature_points; ++q)
          for (unsigned int i=0; i<local.size(); ++i)
            for (unsigned int j=0; j<local.size(); ++j)
              {
                // Cancel the base assembler's -s_p(q_i,div phi_j), then
                // insert the conservative weak block. No load projection.
                const double cancel=values[intro.extractors.pressure].value(local[i],q)
                                    *values[intro.extractors.velocities].divergence(local[j],q);
                const double weak=scratch.reference_densities[q]
                                  *(values[intro.extractors.pressure].gradient(local[i],q)
                                    *values[intro.extractors.velocities].value(local[j],q));
                data.local_matrix(i,j)+=this->get_pressure_scaling()*(cancel+weak)*values.JxW(q);
              }
      }
  };

  template <int dim>
  void export_system(const aspect::SimulatorAccess<dim> &sim, const bool final, const bool capture_solution=false)
  {
    using namespace dealii;
    aspect::Adjoint::StokesAdjointSolver<dim> access(const_cast<aspect::Simulator<dim>&>(sim.get_simulator()));
    const auto view=access.assembled_linearization();
    const auto comm=sim.get_mpi_communicator();
    const unsigned int nv=view.matrix.block(0,0).m(),np=view.matrix.block(1,1).m(),n=nv+np;
    AssertThrow(n<=1000,ExcMessage("Compatibility probe is restricted to tiny systems."));
    std::map<std::string,std::vector<double>> arrays;
    const auto sum=[&](std::vector<double> &v)
    {
      std::vector<double> out(v.size());
      Utilities::MPI::sum(v,comm,out);
      v.swap(out);
    };
    auto &matrix=arrays["matrix"];
    auto &rhs=arrays["rhs"];
    auto &constrained=arrays["constrained"];
    matrix.resize(n*n);
    rhs.resize(n);
    constrained.resize(n);
    for (unsigned int b=0; b<2; ++b)
      for (const auto i : view.partitioning[b])
        {
          const unsigned int gi=(b ? nv : 0)+i;
          constrained[gi]=view.constraints.is_constrained(gi);
          rhs[gi]=view.right_hand_side.block(b)[i];
          for (unsigned int c=0; c<2; ++c)
            for (auto entry=view.matrix.block(b,c).begin(i); entry!=view.matrix.block(b,c).end(i); ++entry)
              matrix[gi*n+(c ? nv : 0)+entry->column()]=entry->value();
        }
    auto &coords=arrays["coordinates"];
    auto &component=arrays["components"];
    coords.resize(n*dim);
    component.resize(n);
    std::vector<double> counts(n);
    const auto &fe=sim.get_fe();
    std::vector<types::global_dof_index> indices(fe.dofs_per_cell);
    for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          cell->get_dof_indices(indices);
          for (unsigned int i=0; i<fe.dofs_per_cell; ++i)
            if (indices[i]<n && sim.get_dof_handler().locally_owned_dofs().is_element(indices[i]) && counts[indices[i]]==0)
              {
                const auto gi=indices[i];
                counts[gi]=1;
                component[gi]=fe.system_to_component_index(i).first;
                const auto p=sim.get_mapping().transform_unit_to_real_cell(cell,fe.get_unit_support_points()[i]);
                for (unsigned int d=0; d<dim; ++d)
                  coords[gi*dim+d]=p[d];
              }
        }
    // Independent parameter directions for the frozen fixture. beta controls
    // rho0 = rho_star exp(beta*depth); load controls only buoyancy density.
    auto &dbeta=arrays["matrix_beta_derivative"];
    auto &dload=arrays["rhs_load_derivative"];
    dbeta.resize(n*n);
    dload.resize(n);
    FEValues<dim> values(sim.get_mapping(),fe,sim.introspection().quadratures.velocities,
                         update_values|update_gradients|update_quadrature_points|update_JxW_values);
    const auto &intro=sim.introspection();
    for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          cell->get_dof_indices(indices);
          values.reinit(cell);
          for (unsigned int q=0; q<values.n_quadrature_points; ++q)
            {
              const auto &point=values.quadrature_point(q);
              const auto gravity=sim.get_gravity_model().gravity_vector(point);
              const double depth=sim.get_geometry_model().depth(point);
              const double rho=sim.get_adiabatic_conditions().density(point);
              const double density_direction=(std::sin(2*numbers::PI*point[0])+0.7*std::cos(2*numbers::PI*point[0]))
                                             *std::sin(numbers::PI*point[dim-1]);
              for (unsigned int i=0; i<fe.dofs_per_cell; ++i)
                if (indices[i]<n)
                  {
                    dload[indices[i]]+=density_direction*(gravity*values[intro.extractors.velocities].value(i,q))*values.JxW(q);
                    for (unsigned int j=0; j<fe.dofs_per_cell; ++j)
                      if (indices[j]<n)
                        {
                          const auto phi=values[intro.extractors.velocities].value(j,q);
                          const double contribution=conservative()
                                                    ? rho*depth*(values[intro.extractors.pressure].gradient(i,q)*phi)
                                                    : -values[intro.extractors.pressure].value(i,q)*(gravity/gravity.norm()*phi);
                          dbeta[indices[i]*n+indices[j]]+=view.pressure_scaling*contribution*values.JxW(q);
                        }
                  }
            }
        }
    if (final || capture_solution)
      {
        auto &solution=arrays["physical_solution"];
        solution.resize(n);
        for (unsigned int b=0; b<2; ++b)
          for (const auto i : view.partitioning[b])
            solution[(b ? nv : 0)+i]=sim.get_solution().block(b)[i];
      }
    for (auto &entry : arrays)
      sum(entry.second);
    sum(counts);
    for (const auto count : counts)
      AssertThrow(count==1,ExcMessage("Missing or duplicate DoF support point."));
    if (Utilities::MPI::this_mpi_process(comm)==0)
      {
        std::ofstream out(sim.get_output_directory()+(final ? "final_system.json" : "assembled_system.json"));
        out<<std::setprecision(17)<<"{\"dimension\":"<<dim<<",\"nv\":"<<nv<<",\"np\":"<<np
           <<",\"scaling\":"<<view.pressure_scaling<<",\"conservative\":"<<conservative()
           <<",\"postprocess_snapshot\":"<<final;
        for (const auto &entry : arrays)
          {
            out<<",\""<<entry.first<<"\":[";
            for (unsigned int i=0; i<entry.second.size(); ++i)
              out<<(i ? "," : "")<<entry.second[i];
            out<<"]";
          }
        out<<"}\n";
        AssertThrow(out.good(),ExcMessage("Cannot write forward probe export."));
      }
  }

  template <int dim>
  void solved(const aspect::SimulatorAccess<dim> &sim,const unsigned int schur_iterations,
              const unsigned int velocity_iterations,const dealii::SolverControl &cheap,
              const dealii::SolverControl &expensive)
  {
    export_system(sim,false,cheap.last_check()==dealii::SolverControl::success
                  || expensive.last_check()==dealii::SolverControl::success);
    if (dealii::Utilities::MPI::this_mpi_process(sim.get_mpi_communicator())==0)
      {
        std::ofstream out(sim.get_output_directory()+"solver_controls.json");
        out<<std::setprecision(17)<<"{\"schur_iterations\":"<<schur_iterations
           <<",\"velocity_iterations\":"<<velocity_iterations;
        const auto write=[&](const std::string &name,const dealii::SolverControl &control)
        {
          out<<",\""<<name<<"\":{\"success\":"<<(control.last_check()==dealii::SolverControl::success)
             <<",\"step\":"<<control.last_step()<<",\"tolerance\":"<<control.tolerance()<<",\"last\":";
          if (std::isfinite(control.last_value())) out<<control.last_value();
          else out<<"null";
          out<<",\"history\":[";
          if (control.last_step()!=dealii::numbers::invalid_unsigned_int)
            {
              const auto &history=control.get_history_data();
              for (unsigned int i=0; i<history.size(); ++i)
                out<<(i ? "," : "")<<history[i];
            }
          out<<"]}";
        };
        write("cheap",cheap);
        write("expensive",expensive);
        out<<"}\n";
      }
  }

  template <int dim>
  class ForwardProbe : public aspect::Postprocess::Interface<dim>, public aspect::SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(dealii::TableHandler &) override
      {
        export_system(*this,true);
        return {"Forward compatibility audit",conservative() ? "experimental conservative" : "original normalized"};
      }
  };

  ASPECT_REGISTER_POSTPROCESSOR(ForwardProbe,"m2a forward probe","Test-only actual Stokes solver residual audit.")

  template <int dim>
  void connect(aspect::SimulatorSignals<dim> &signals)
  {
    dealii::deal_II_exceptions::suppress_stacktrace_in_exceptions();
    signals.post_stokes_solver.connect(&solved<dim>);
    signals.modify_pressure_scaling.connect([](const double,const double,const double)
    {
      return scale();
    });
    signals.set_assemblers.connect([](const aspect::SimulatorAccess<dim> &,aspect::Assemblers::Manager<dim> &manager)
    {
      if (conservative())
        {
          unsigned int replaced=0;
          for (auto &entry : manager.stokes_system)
            if (typeid(*entry)==typeid(aspect::Assemblers::StokesImplicitReferenceDensityCompressibilityTerm<dim>))
              {
                entry=std::make_unique<ConservativeAdjustment<dim>>();
                ++replaced;
              }
          AssertThrow(replaced==1,dealii::ExcMessage("Conservative fixture requires exactly one implicit reference term."));
        }
    });
  }

  ASPECT_REGISTER_SIGNALS_CONNECTOR(connect<2>,connect<3>)
}

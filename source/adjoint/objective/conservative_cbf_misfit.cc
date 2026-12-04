/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/objective/conservative_cbf_misfit.h>
#include <aspect/adjoint/operators/stokes_adjoint_solver.h>
#include <aspect/postprocess/dynamic_topography.h>
#include <aspect/simulator.h>
#include <deal.II/base/quadrature_lib.h>
#include <cmath>
namespace aspect
{
  namespace Adjoint
  {
    template<int dim> ConservativeCBFMisfit<dim>::ConservativeCBFMisfit():surface_target(1),cmb_target(1) {}
    template<int dim> void ConservativeCBFMisfit<dim>::declare_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Adjoint");
      prm.enter_subsection("Conservative CBF misfit");
      prm.declare_entry("Surface weight","1",Patterns::Double(0),"Nonnegative surface objective weight.");
      prm.declare_entry("CMB weight","0",Patterns::Double(0),"Nonnegative CMB objective weight; both weights may be positive for a mixed objective.");
      prm.declare_entry("Density control space","continuous Q1",Patterns::Selection("continuous Q1|P0|DG"),"Only continuous Q1 is supported. P0/DG density with a CBF denominator has no admitted trace operator.");
      prm.enter_subsection("Surface target");
      Functions::ParsedFunction<dim>::declare_parameters(prm,1);
      prm.leave_subsection();
      prm.enter_subsection("CMB target");
      Functions::ParsedFunction<dim>::declare_parameters(prm,1);
      prm.leave_subsection();
      prm.leave_subsection();
      prm.leave_subsection();
    }
    template<int dim> void ConservativeCBFMisfit<dim>::parse_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Adjoint");
      prm.enter_subsection("Conservative CBF misfit");
      surface_weight=prm.get_double("Surface weight");
      cmb_weight=prm.get_double("CMB weight");
      AssertThrow(std::isfinite(surface_weight) && std::isfinite(cmb_weight) && surface_weight+cmb_weight>0,ExcMessage("Conservative CBF requires finite nonnegative weights and a nonzero objective."));
      AssertThrow(prm.get("Density control space")=="continuous Q1",ExcMessage("P0/DG density with the CBF denominator is unsupported. Select continuous Q1 density; P0 viscosity remains supported."));
      prm.enter_subsection("Surface target");
      surface_target.parse_parameters(prm);
      prm.leave_subsection();
      prm.enter_subsection("CMB target");
      cmb_target.parse_parameters(prm);
      prm.leave_subsection();
      prm.leave_subsection();
      prm.leave_subsection();
    }
    template<int dim> std::set<std::string> ConservativeCBFMisfit<dim>::required_forward_postprocessors() const
    {
      return {"dynamic topography"};
    }
    template<int dim> double ConservativeCBFMisfit<dim>::integrate_boundary(const bool bottom,LinearAlgebra::BlockVector *seed) const
    {
      const auto &intro=this->introspection();
      const auto &fe=this->get_fe();
      const auto comm=this->get_mpi_communicator();
      const auto &native=this->get_postprocess_manager().template get_matching_active_plugin<Postprocess::DynamicTopography<dim>>();
      const auto id=this->get_geometry_model().translate_symbolic_boundary_name_to_id(bottom ? "bottom":"top");
      const double weight=bottom ? cmb_weight:surface_weight;
      const auto &target=bottom ? cmb_target:surface_target;
      QGauss<dim-1> quadrature(3);
      FEFaceValues<dim> face(this->get_mapping(),fe,quadrature,update_values|update_quadrature_points|update_JxW_values);
      if (seed)
        {
          seed->reinit(intro.index_sets.system_partitioning,comm);
          *seed=0;
          seed->compress(VectorOperation::insert);
          const types::global_dof_index i=0;
          const double zero=0;
          for (unsigned int b=0; b<seed->n_blocks(); ++b)seed->block(b).add(0,&i,&zero);
        }
      std::vector<double> h(quadrature.size());
      double value=0;
      for (const auto &cell:this->get_dof_handler().active_cell_iterators())if (cell->is_locally_owned())for (const auto f:cell->face_indices())if (cell->at_boundary(f) && cell->face(f)->boundary_id()==id)
              {
                face.reinit(cell,f);
                face[intro.extractors.temperature].get_function_values(native.topography_vector(),h);
                Vector<double> local(fe.dofs_per_cell);
                for (unsigned int q=0; q<quadrature.size(); ++q)
                  {
                    const double residual=h[q]-target.value(face.quadrature_point(q));
                    AssertThrow(std::isfinite(residual),ExcMessage("Nonfinite CBF objective sample."));
                    value+=.5*weight*residual*residual*face.JxW(q);
                    if (seed)for (unsigned int i=0; i<fe.dofs_per_cell; ++i)local[i]+=weight*residual*face[intro.extractors.temperature].value(i,q)*face.JxW(q);
                  }
                if (seed)cell->distribute_local_to_global(local,*seed);
              }
      if (seed)seed->compress(VectorOperation::add);
      return Utilities::MPI::sum(value,comm);
    }
    template<int dim> double ConservativeCBFMisfit<dim>::evaluate() const
    {
      return integrate_boundary(false,nullptr)+integrate_boundary(true,nullptr);
    }
    template<int dim> std::vector<ConservativeCBFResult<dim>> ConservativeCBFMisfit<dim>::direct_paths() const
    {
      ConservativeCBF<dim> cbf(this->get_simulator());
      std::vector<ConservativeCBFResult<dim>> result;
      for (const bool bottom:
      {
        false,true
      })
      {
        LinearAlgebra::BlockVector seed;
        integrate_boundary(bottom,&seed);
        result.push_back(cbf.apply(seed,bottom ? Postprocess::DynamicTopographyBoundary::cmb:Postprocess::DynamicTopographyBoundary::surface));
      }
      return result;
    }
    template<int dim> Objective::NativeConservativeSeed<dim> ConservativeCBFMisfit<dim>::native_conservative_seed() const
    {
      Objective::NativeConservativeSeed<dim> result;
      result.physical_state.reinit(this->introspection().index_sets.system_partitioning,this->get_mpi_communicator());
      result.physical_state=0;result.direct_paths=direct_paths();
      for(const auto &path:result.direct_paths)result.physical_state+=path.physical_state_dual;
      // Native curved CBF need not be gauge invariant before N^T. No legacy
      // pressure-sum assertion, E^T or scaling is applied in this capability.
      return result;
    }
    template<int dim> void ConservativeCBFMisfit<dim>::assemble_adjoint_right_hand_side(LinearAlgebra::BlockVector &rhs) const
    {
      last_gradients.reset();
      const auto paths=direct_paths();
      const auto comm=this->get_mpi_communicator();
      LinearAlgebra::BlockVector physical(this->introspection().index_sets.system_partitioning,comm);
      physical=0;
      for (const auto &path:paths)physical+=path.physical_state_dual;
      const double pressure_sum=physical.block(1).mean_value()*physical.block(1).size();
      AssertThrow(std::abs(pressure_sum)<1e-10*std::max(1.0,physical.l2_norm()),ExcMessage("Unprojected CBF physical pressure seed failed gauge invariance."));
      // Exact E^T on the closed affine constraint graph. Handle remote masters
      // collectively rather than silently dropping constrained entries.
      LinearAlgebra::BlockVector condensed(this->introspection().index_sets.system_partitioning,comm);
      condensed=0;
      condensed.compress(VectorOperation::insert);
      const types::global_dof_index empty_index=0;
      const double zero=0;
      for (unsigned int b=0; b<condensed.n_blocks(); ++b)condensed.block(b).add(0,&empty_index,&zero);
      const auto &constraints=this->get_current_constraints();
      for (const auto i:physical.locally_owned_elements())
        {
          const double value=physical(i);
          if (value==0)continue;
          if (constraints.is_constrained(i))
            {
              const auto *entries=constraints.get_constraint_entries(i);
              for (const auto &entry:*entries)
                {
                  const auto j=entry.first;
                  const double contribution=value*entry.second;
                  condensed.add(1,&j,&contribution);
                }
            }
          else condensed.add(1,&i,&value);
        }
      condensed.compress(VectorOperation::add);
      condensed.block(1)*=this->get_pressure_scaling();
      rhs+=condensed;
    }
    template<int dim> void ConservativeCBFMisfit<dim>::finalize_controls(const LinearAlgebra::BlockVector &positive_adjoint) const
    {
      if (!controls)controls=std::make_unique<ConservativeCBFControls<dim>>(this->get_simulator());
      last_gradients=std::make_unique<ConservativeCBFControlGradients>(controls->evaluate(positive_adjoint,direct_paths()));
    }
    template<int dim> const ConservativeCBFControlGradients &ConservativeCBFMisfit<dim>::gradients() const
    {
      AssertThrow(last_gradients!=nullptr,ExcMessage("No accepted conservative CBF gradient is available."));
      return *last_gradients;
    }
    template<int dim> const Q1DensityControl<dim> &ConservativeCBFMisfit<dim>::density_space() const
    {
      AssertThrow(controls!=nullptr && last_gradients!=nullptr,ExcMessage("No accepted conservative CBF control space is available."));
      return controls->density_space();
    }
    ASPECT_REGISTER_ADJOINT_OBJECTIVE(ConservativeCBFMisfit,"conservative CBF misfit","Positive-seed instantaneous conservative CBF objective; CG1 density and P0 viscosity controls, separately gated.")
  }
}

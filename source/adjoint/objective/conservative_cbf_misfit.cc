/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/objective/automatic_loss.h>
#include <aspect/adjoint/objective/conservative_cbf_misfit.h>
#include <aspect/adjoint/operators/stokes_adjoint_solver.h>
#include <aspect/postprocess/dynamic_topography.h>
#include <aspect/simulator.h>
#include <deal.II/base/quadrature_lib.h>
#include <cmath>
#include <fstream>
#include <iomanip>
namespace aspect
{
  namespace Adjoint
  {
    template<int dim> ConservativeCBFMisfit<dim>::ConservativeCBFMisfit():surface_target(1),cmb_target(1) {}
    template<int dim> void ConservativeCBFMisfit<dim>::declare_parameters(ParameterHandler &prm)
    {
      prm.enter_subsection("Adjoint");
      prm.enter_subsection("Conservative CBF misfit");
      prm.declare_entry("Samples file","",Patterns::Anything(),
                        "Serial surface and CMB samples in native face quadrature order. Overrides analytic targets.");
      prm.declare_entry("Write samples","false",Patterns::Bool(),
                        "Write the latest serial prediction to cbf_samples.txt in the output directory.");
      prm.declare_entry("Write face patches","false",Patterns::Bool(),
                        "Export serial spherical shell face coordinates and topography at a 5 by 5 grid for cross-mesh sampling.");
      prm.declare_entry("Loss derivative backend","analytic",Patterns::Selection("analytic|sacado"),
                        "Differentiate the scalar loss before the existing observation transpose.");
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
      const auto file=prm.get("Samples file");
      write_samples=prm.get_bool("Write samples");
      write_patches=prm.get_bool("Write face patches");
      AssertThrow(!write_patches || dim==3,ExcMessage("Face patch export requires 3D."));
      AssertThrow((file.empty() && !write_samples && !write_patches) || Utilities::MPI::n_mpi_processes(this->get_mpi_communicator())==1,
                  ExcMessage("CBF sample I/O requires serial execution."));
      observations={};
      if (!file.empty())
        {
          std::ifstream input(file);
          AssertThrow(input,ExcMessage("Cannot read CBF samples from "+file));
          while (input>>std::ws && !input.eof())
            {
              unsigned int boundary;
              Sample sample;
              double weight;
              AssertThrow(input>>boundary && boundary<2,ExcMessage("Expected CBF boundary 0 or 1."));
              for (unsigned int k=0;k<dim;++k)
                AssertThrow(input>>sample.position[k] && std::isfinite(sample.position[k]),ExcMessage("Invalid CBF position."));
              AssertThrow(input>>sample.height>>weight && std::isfinite(sample.height) && std::isfinite(weight) && weight>0.,
                          ExcMessage("Expected finite CBF height and positive quadrature weight."));
              observations[boundary].push_back(sample);
            }
          AssertThrow(input.eof() && !observations[0].empty() && !observations[1].empty(),
                      ExcMessage("CBF file must contain surface and CMB samples."));
        }
      automatic_loss=prm.get("Loss derivative backend")=="sacado";
      if (automatic_loss) Objective::require_sacado();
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
      const auto &samples=observations[bottom];
      std::size_t index=0;
      std::ofstream output;
      if (!seed && write_samples)
        {
          output.open(this->get_output_directory()+"cbf_samples.txt",bottom ? std::ios::app : std::ios::trunc);
          AssertThrow(output,ExcMessage("Cannot write CBF samples."));
          output<<std::setprecision(17);
        }
      std::ofstream patches;
      std::unique_ptr<FEFaceValues<dim>> patch;
      if (!seed && write_patches)
        {
          patches.open(this->get_output_directory()+"cbf_patches.txt",bottom ? std::ios::app : std::ios::trunc);
          AssertThrow(patches,ExcMessage("Cannot write CBF patches."));
          patches<<std::setprecision(17);
          patch=std::make_unique<FEFaceValues<dim>>(this->get_mapping(),fe,
                  QIterated<dim-1>(QTrapezoid<1>(),4),update_values|update_quadrature_points);
        }
      double value=0;
      for (const auto &cell:this->get_dof_handler().active_cell_iterators())if (cell->is_locally_owned())for (const auto f:cell->face_indices())if (cell->at_boundary(f) && cell->face(f)->boundary_id()==id)
              {
                if (patch)
                  {
                    patch->reinit(cell,f);
                    std::vector<double> heights(patch->n_quadrature_points);
                    (*patch)[intro.extractors.temperature].get_function_values(native.topography_vector(),heights);
                    for (unsigned int q=0;q<heights.size();++q)
                      patches<<bottom<<' '<<patch->get_quadrature().point(q)<<' '
                             <<patch->quadrature_point(q)<<' '<<heights[q]<<'\n';
                  }
                face.reinit(cell,f);
                face[intro.extractors.temperature].get_function_values(native.topography_vector(),h);
                Vector<double> local(fe.dofs_per_cell);
                for (unsigned int q=0; q<quadrature.size(); ++q)
                  {
                    const auto &point=face.quadrature_point(q);
                    if (output.is_open())
                      output<<bottom<<' '<<point<<' '<<h[q]<<' '<<face.JxW(q)<<'\n';
                    if (!samples.empty())
                      AssertThrow(index<samples.size() && samples[index].position.distance(point)<=1e-12*std::max(1.,point.norm()),
                                  ExcMessage("CBF sample location or ordering differs from this mesh."));
                    const double observed=samples.empty() ? target.value(point) : samples[index++].height;
                    AssertThrow(std::isfinite(h[q]-observed),ExcMessage("Nonfinite CBF objective sample."));
                    value+=Objective::squared_loss(h[q],observed,1.,weight)*face.JxW(q);
                    if (seed)
                      {
                        const double dual=Objective::loss_seed(h[q],observed,1.,weight,automatic_loss)*face.JxW(q);
                        for (unsigned int i=0;i<fe.dofs_per_cell;++i)
                          local[i]+=dual*face[intro.extractors.temperature].value(i,q);
                      }
                  }
                if (seed)cell->distribute_local_to_global(local,*seed);
              }
      AssertThrow(index==samples.size(),ExcMessage("Unexpected trailing CBF samples."));
      if (output.is_open())
        {
          output.close();
          AssertThrow(output,ExcMessage("Failed writing CBF samples."));
        }
      if (patch)
        {
          patches.close();
          AssertThrow(patches,ExcMessage("Failed writing CBF patches."));
        }
      if (seed)seed->compress(VectorOperation::add);
      return Utilities::MPI::sum(value,comm);
    }
    template<int dim> double ConservativeCBFMisfit<dim>::evaluate() const
    {
      const double surface=integrate_boundary(false,nullptr);
      return surface+integrate_boundary(true,nullptr);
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

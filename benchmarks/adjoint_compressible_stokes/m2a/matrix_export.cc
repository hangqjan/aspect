/*
  Copyright (C) 2026 by the ASPECT authors.
  This file is part of ASPECT and is licensed under the GNU GPL version 2 or later.
*/

#include <aspect/adjoint/operators/stokes_adjoint_solver.h>
#include <aspect/material_model/simple.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator.h>
#include <aspect/simulator/assemblers/stokes.h>
#include <aspect/simulator/solver/stokes_block.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace
{
  double setting(const char *name, const double fallback)
  {
    const auto value = std::getenv(name);
    return value ? std::stod(value) : fallback;
  }

  template <int dim>
  aspect::Assemblers::Manager<dim> *&assemblers()
  {
    static aspect::Assemblers::Manager<dim> *manager = nullptr;
    return manager;
  }

  template <int dim>
  class FrozenMaterial : public aspect::MaterialModel::Simple<dim>
  {
    public:
      bool is_compressible() const override
      {
        return setting("M2A_COMPRESSIBLE",1) != 0;
      }

      void evaluate(const aspect::MaterialModel::MaterialModelInputs<dim> &in,
                    aspect::MaterialModel::MaterialModelOutputs<dim> &out) const override
      {
        aspect::MaterialModel::Simple<dim>::evaluate(in,out);
        for (unsigned int q=0; q<in.n_evaluation_points(); ++q)
          {
            const auto &p = in.position[q];
            out.viscosities[q] = 1 + 0.2*std::cos(2*dealii::numbers::PI*p[0])*std::sin(dealii::numbers::PI*p[dim-1]);
            out.densities[q] = 1 + setting("M2A_LOAD",0.1)*(std::sin(2*dealii::numbers::PI*p[0])+0.7*std::cos(2*dealii::numbers::PI*p[0]))*std::sin(dealii::numbers::PI*p[dim-1]);
            out.compressibilities[q] = 0;
          }
      }
  };

  ASPECT_REGISTER_MATERIAL_MODEL(FrozenMaterial,"m2a frozen mechanical material",
                                 "Test-only spatially variable, frozen mechanical coefficients.")

  template <int dim>
  class MatrixExport : public aspect::Postprocess::Interface<dim>, public aspect::SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(dealii::TableHandler &) override
      try
        {
          using namespace aspect;
          // This explicit no-solve fixture assembles the simulator, then all
          // exports/actions are read-only. The underlying simulator is mutable.
          Adjoint::StokesAdjointSolver<dim> access(const_cast<Simulator<dim>&>(this->get_simulator()));
          access.assemble_for_diagnostics(setting("M2A_SCALING",2.3));
          this->get_pcout() << "M2a: assembled primal matrix and RHS" << std::endl;
          const auto view = access.assembled_linearization();
          const auto comm = this->get_mpi_communicator();
          const auto &intro = this->introspection();
          const unsigned int nv = view.matrix.block(0,0).m();
          const unsigned int np = view.matrix.block(1,1).m();
          const unsigned int n = nv+np;
          AssertThrow(n <= 1000, dealii::ExcMessage("Dense M2a export is restricted to tiny systems."));
          std::map<std::string,std::vector<double>> arrays;
          const auto sum = [&](std::vector<double> &v)
          {
            std::vector<double> result(v.size());
            dealii::Utilities::MPI::sum(v,comm,result);
            v.swap(result);
          };
          const auto collect = [&](const aspect::LinearAlgebra::BlockVector &v)
          {
            std::vector<double> result(n);
            for (unsigned int b=0; b<2; ++b)
              for (const auto i : v.block(b).locally_owned_elements())
                result[(b==0 ? 0 : nv)+i] = v.block(b)[i];
            sum(result);
            return result;
          };
          const auto matrix = [&]()
          {
            std::vector<double> result(n*n);
            for (unsigned int b=0; b<2; ++b)
              for (unsigned int c=0; c<2; ++c)
                for (const auto i : view.partitioning[b])
                  for (auto entry=view.matrix.block(b,c).begin(i); entry!=view.matrix.block(b,c).end(i); ++entry)
                    result[((b==0 ? 0 : nv)+i)*n+(c==0 ? 0 : nv)+entry->column()] = entry->value();
            sum(result);
            return result;
          };
          arrays["matrix"] = matrix();
          arrays["rhs"] = collect(view.right_hand_side);
          this->get_pcout() << "M2a: exported stored matrix" << std::endl;

          // E maps independent algebraic values to constrained physical values.
          // Keep dummy constrained rows out of every physical rank calculation.
          auto &embedding = arrays["embedding"];
          auto &constrained = arrays["constrained"];
          embedding.resize(n*n);
          constrained.resize(n);
          for (unsigned int b=0; b<2; ++b)
            for (const auto j : view.partitioning[b])
              {
                const unsigned int i = (b==0 ? 0 : nv)+j;
                if (view.constraints.is_constrained(i))
                  {
                    constrained[i] = 1;
                    AssertThrow(view.constraints.get_inhomogeneity(i)==0,
                                dealii::ExcMessage("M2a oracle requires homogeneous constraints."));
                    for (const auto &entry : *view.constraints.get_constraint_entries(i))
                      {
                        AssertThrow(entry.first<n && !view.constraints.is_constrained(entry.first),
                                    dealii::ExcMessage("M2a requires closed Stokes-only constraint masters."));
                        embedding[i*n+entry.first] = entry.second;
                      }
                  }
                else
                  embedding[i*n+i] = 1;
              }
          sum(embedding);
          sum(constrained);

          // Independently re-execute actual initialized forward assemblers before
          // constraint condensation. The Python oracle forms E^T Kraw E itself.
          const auto &fe = this->get_fe();
          unsigned int nlocal=0;
          for (unsigned int i=0; i<fe.dofs_per_cell; ++i)
            nlocal += intro.is_stokes_component(fe.system_to_component_index(i).first);
          const bool reference = this->get_parameters().formulation_mass_conservation ==
                                 Parameters<dim>::Formulation::MassConservation::implicit_reference_density_profile;
          aspect::internal::Assembly::Scratch::StokesSystem<dim> scratch(
            fe,this->get_mapping(),intro.quadratures.velocities,intro.face_quadratures.velocities,
            update_values|update_gradients|update_quadrature_points|update_JxW_values,
            update_values,this->n_compositional_fields(),nlocal,false,reference,true,false,false);
          auto &raw = arrays["raw_matrix"];
          auto &raw_rhs = arrays["raw_rhs"];
          auto &coordinates = arrays["coordinates"];
          auto &components = arrays["components"];
          raw.resize(n*n);
          raw_rhs.resize(n);
          coordinates.resize(n*dim);
          components.resize(n);
          std::vector<double> counts(n);
          for (const auto &cell : this->get_dof_handler().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                scratch.reinit(cell);
                cell->get_dof_indices(scratch.local_dof_indices);
                aspect::internal::Assembly::CopyData::StokesSystem<dim> data(nlocal,view.pressure_rhs_compatibility);
                data.extract_stokes_dof_indices(scratch.local_dof_indices,intro,fe);
                scratch.material_model_inputs.reinit(scratch.finite_element_values,cell,intro,view.linearization_point);
                scratch.material_model_inputs.requested_properties = MaterialModel::MaterialProperties::equation_of_state_properties
                                                                     | MaterialModel::MaterialProperties::viscosity
                                                                     | MaterialModel::MaterialProperties::additional_outputs;
                for (const auto &assembler : assemblers<dim>()->stokes_system)
                  assembler->create_additional_material_model_outputs(scratch.material_model_outputs);
                this->get_material_model().evaluate(scratch.material_model_inputs,scratch.material_model_outputs);
                scratch.finite_element_values[intro.extractors.velocities].get_function_values(view.linearization_point,scratch.velocity_values);
                if (reference)
                  for (unsigned int q=0; q<scratch.finite_element_values.n_quadrature_points; ++q)
                    {
                      const auto &p = scratch.material_model_inputs.position[q];
                      scratch.reference_densities[q] = this->get_adiabatic_conditions().density(p);
                      scratch.reference_densities_depth_derivative[q] = this->get_adiabatic_conditions().density_derivative(p);
                    }
                for (const auto &assembler : assemblers<dim>()->stokes_system)
                  assembler->execute(scratch,data);
                for (unsigned int i=0; i<nlocal; ++i)
                  {
                    const auto gi = data.local_dof_indices[i];
                    raw_rhs[gi] += data.local_rhs[i];
                    for (unsigned int j=0; j<nlocal; ++j)
                      raw[gi*n+data.local_dof_indices[j]] += data.local_matrix(i,j);
                  }
                for (unsigned int i=0; i<fe.dofs_per_cell; ++i)
                  if (intro.is_stokes_component(fe.system_to_component_index(i).first))
                    {
                      const auto gi = scratch.local_dof_indices[i];
                      if (this->get_dof_handler().locally_owned_dofs().is_element(gi) && counts[gi]==0)
                        {
                          counts[gi] = 1;
                          components[gi] = fe.system_to_component_index(i).first;
                          const auto p = this->get_mapping().transform_unit_to_real_cell(cell,fe.get_unit_support_points()[i]);
                          for (unsigned int d=0; d<dim; ++d)
                            coordinates[gi*dim+d] = p[d];
                        }
                    }
              }
          sum(raw);
          sum(raw_rhs);
          sum(coordinates);
          sum(components);
          sum(counts);
          for (const double count : counts)
            AssertThrow(count==1, dealii::ExcMessage("Each DoF must have one exported support point."));
          this->get_pcout() << "M2a: reassembled raw matrix" << std::endl;

          const auto fill = [&](aspect::LinearAlgebra::BlockVector &v, const double phase, const int selected)
          {
            v=0;
            for (unsigned int b=0; b<2; ++b)
              for (const auto j : v.block(b).locally_owned_elements())
                {
                  const unsigned int i=(b==0 ? 0 : nv)+j;
                  double argument=phase+0.37*components[i];
                  for (unsigned int d=0; d<dim; ++d)
                    argument += (d+1.3)*coordinates[i*dim+d];
                  if (constrained[i]==0 && (selected<0 || selected==static_cast<int>(b)))
                    v.block(b)[j]=std::sin(argument);
                }
            v.compress(VectorOperation::insert);
          };
          aspect::internal::StokesBlock K(view.matrix);
          for (int selected=-1; selected<2; ++selected)
            {
              const auto label=std::to_string(selected+1);
              aspect::LinearAlgebra::BlockVector x(view.partitioning,comm),y(view.partitioning,comm),out(view.partitioning,comm);
              fill(x,0.2,selected);
              fill(y,1.1,selected);
              arrays["x"+label]=collect(x);
              arrays["y"+label]=collect(y);
              K.vmult(out,x);
              arrays["Kx"+label]=collect(out);
              K.Tvmult(out,y);
              arrays["KTy"+label]=collect(out);
              out=y;
              K.vmult_add(out,x);
              arrays["add"+label]=collect(out);
              out=x;
              K.Tvmult_add(out,y);
              arrays["Tadd"+label]=collect(out);
              K.residual(out,x,y);
              arrays["residual"+label]=collect(out);
            }
          AssertThrow(matrix()==arrays["matrix"], dealii::ExcMessage("Read-only actions changed the matrix."));
          this->get_pcout() << "M2a: applied matrix and transpose probes" << std::endl;

          aspect::LinearAlgebra::BlockVector probe(intro.index_sets.system_partitioning,comm);
          fill(probe,0.7,-1);
          arrays["compatibility_input"]=collect(probe);
          access.apply_primal_pressure_rhs_compatibility(probe);
          arrays["compatibility_output"]=collect(probe);
          if (view.pressure_rhs_compatibility)
            arrays["pressure_integrals"]=collect(view.pressure_shape_integrals);
          this->get_pcout() << "M2a: applied RHS compatibility map" << std::endl;

          // Independently integrate the exact quadratures used by the primal
          // normalization. Surface normalization is affine when p_surface != 0.
          auto &gauge=arrays["gauge_integrals"];
          gauge.resize(n);
          const bool surface=this->get_parameters().pressure_normalization=="surface";
          FEValues<dim> volume_values(this->get_mapping(),fe,intro.quadratures.pressure,update_values|update_JxW_values);
          FEFaceValues<dim> face_values(this->get_mapping(),fe,intro.face_quadratures.pressure,update_values|update_JxW_values);
          const auto top=this->get_geometry_model().translate_symbolic_boundary_name_to_id("top");
          std::vector<dealii::types::global_dof_index> indices(fe.dofs_per_cell);
          double measure=0;
          for (const auto &cell : this->get_dof_handler().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                cell->get_dof_indices(indices);
                const auto integrate=[&](const FEValuesBase<dim> &values)
                {
                  for (unsigned int q=0; q<values.n_quadrature_points; ++q)
                    {
                      measure+=values.JxW(q);
                      for (unsigned int i=0; i<fe.dofs_per_cell; ++i)
                        if (fe.system_to_component_index(i).first==intro.component_indices.pressure)
                          gauge[indices[i]]+=values[intro.extractors.pressure].value(i,q)*values.JxW(q);
                    }
                };
                if (surface)
                  {
                    for (const auto f : cell->face_indices())
                      if (cell->face(f)->at_boundary() && cell->face(f)->boundary_id()==top)
                        {
                          face_values.reinit(cell,f);
                          integrate(face_values);
                        }
                  }
                else
                  {
                    volume_values.reinit(cell);
                    integrate(volume_values);
                  }
              }
          sum(gauge);
          measure=dealii::Utilities::MPI::sum(measure,comm);
          for (auto &value : gauge)
            value/=measure;
          fill(probe,0.9,-1);
          view.constraints.distribute(probe);
          arrays["normalization_input"]=collect(probe);
          aspect::LinearAlgebra::BlockVector ghosted(intro.index_sets.system_partitioning,intro.index_sets.system_relevant_partitioning,comm);
          ghosted=probe;
          this->normalize_pressure(ghosted);
          arrays["normalization_output"]=collect(ghosted);
          ghosted=0;
          this->normalize_pressure(ghosted);
          arrays["normalization_offset"]=collect(ghosted);

          if (dealii::Utilities::MPI::this_mpi_process(comm)==0)
            {
              std::ofstream out(this->get_output_directory()+"matrix.json");
              out << std::setprecision(17) << "{\"dimension\":" << dim << ",\"nv\":" << nv << ",\"np\":" << np
                  << ",\"scaling\":" << view.pressure_scaling << ",\"volume\":" << view.volume
                  << ",\"compatibility\":" << view.pressure_rhs_compatibility;
              for (const auto &entry : arrays)
                {
                  out << ",\"" << entry.first << "\":[";
                  for (unsigned int i=0; i<entry.second.size(); ++i)
                    out << (i ? "," : "") << entry.second[i];
                  out << "]";
                }
              out << "}\n";
              AssertThrow(out.good(),dealii::ExcMessage("Cannot write matrix oracle export."));
            }
          return {"M2a matrix export",std::to_string(n)+" algebraic DoFs"};
        }
      catch (const dealii::ExceptionBase &error)
        {
          // Avoid platform-specific stack-trace expansion in the test plugin.
          // Preserve the actual exception diagnostic and fail the run.
          std::ostringstream message;
          error.print_exc_data(message);
          error.print_info(message);
          throw std::runtime_error(message.str());
        }
  };

  ASPECT_REGISTER_POSTPROCESSOR(MatrixExport,"m2a matrix export",
                                "Assembly-only, tiny-system Stokes matrix and transpose diagnostic.")

  template <int dim>
  void connect(aspect::SimulatorSignals<dim> &signals)
  {
    dealii::deal_II_exceptions::suppress_stacktrace_in_exceptions();
    signals.set_assemblers.connect([](const aspect::SimulatorAccess<dim> &,aspect::Assemblers::Manager<dim> &manager)
    {
      assemblers<dim>()=&manager;
    });
  }

  ASPECT_REGISTER_SIGNALS_CONNECTOR(connect<2>,connect<3>)
}

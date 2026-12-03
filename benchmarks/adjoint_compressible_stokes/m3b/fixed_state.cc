/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/material_model/simple.h>
#include <aspect/postprocess/dynamic_topography.h>
#include <aspect/postprocess/boundary_pressures.h>
#include <aspect/adjoint/core/simulator_state.h>
#include <aspect/adjoint/operators/conservative_cbf.h>
#include <aspect/adjoint/operators/dynamic_topography_boundary_operator.h>
#include <aspect/simulator.h>
#include <fstream>
#include <iomanip>
#include <cstdlib>
namespace
{
  double control=0;
  std::string mode;
  double setting(const char *name,double fallback)
  {
    const auto v=std::getenv(name);
    return v ? std::stod(v) : fallback;
  }
  template<int dim> double spatial_direction(const dealii::Point<dim> &p)
  {
    double h=.6+.2*std::sin(3*p[0]+.4*p[dim-1]);
    if constexpr(dim==3)h+=.1*std::cos(2*p[1]);
    return h;
  }
  template<int dim> class Frozen : public aspect::MaterialModel::Simple<dim>
  {
    public:
      bool is_compressible() const override
      {
        return true;
      }
      void evaluate(const aspect::MaterialModel::MaterialModelInputs<dim> &in,aspect::MaterialModel::MaterialModelOutputs<dim> &out) const override
      {
        aspect::MaterialModel::Simple<dim>::evaluate(in,out);
        for (unsigned int q=0; q<in.n_evaluation_points(); ++q)
          {
            const auto &p=in.position[q];
            const double pi=dealii::numbers::PI;
            const bool support=p[dim-1]<1e-12 || p[dim-1]>1-1e-12;
            out.viscosities[q]=1+.2*std::cos(2*pi*p[0])*std::sin(pi*p[dim-1]);
            // Vary boundary density so nodal and quadrature-space denominator
            // derivatives are distinguishable even at fixed Stokes state.
            out.densities[q]=2+.2*std::sin(2*pi*p[0])+.1*std::cos(pi*p[dim-1]);
            if constexpr(dim==3)out.densities[q]+=.1*std::sin(pi*p[1]);
            if (mode=="eta")out.viscosities[q]+=control*spatial_direction(p);
            if (mode=="rho" || (mode=="rho support" && support) || (mode=="rho volume" && !support))out.densities[q]+=control*spatial_direction(p);
            if (mode=="cell rho" && in.current_cell.state()==dealii::IteratorState::valid)
              out.densities[q]+=control*(.3+in.current_cell->center()[0]+2*in.current_cell->center()[dim-1]);
            if (std::getenv("CBF_BAD_BACKGROUND") && in.current_cell.state()==dealii::IteratorState::valid)
              out.densities[q]+=.1*in.current_cell->center()[0];
            out.compressibilities[q]=0;
          }
      }
  };
  ASPECT_REGISTER_MATERIAL_MODEL(Frozen,"conservative CBF frozen","Frozen smooth and trace-sensitive CBF audit material.")

}
#include "paired_map.h"
namespace
{
  template<int dim> class Audit : public aspect::Postprocess::Interface<dim>,public aspect::SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(dealii::TableHandler &) override
      {
        using namespace dealii;
        namespace LA=aspect::LinearAlgebra;
        auto &sim=const_cast<aspect::Simulator<dim>&>(this->get_simulator());
        aspect::Adjoint::ScopedSimulatorState<dim> restore(sim);
        auto &state=const_cast<LA::BlockVector &>(this->get_solution());
        const auto &intro=this->introspection();
        const auto &fe=this->get_fe();
        const auto comm=this->get_mpi_communicator();
        auto &topo=const_cast<aspect::Postprocess::DynamicTopography<dim>&>(this->get_postprocess_manager().template get_matching_active_plugin<aspect::Postprocess::DynamicTopography<dim>>());
        auto &pressures=const_cast<aspect::Postprocess::BoundaryPressures<dim>&>(this->get_postprocess_manager().template get_matching_active_plugin<aspect::Postprocess::BoundaryPressures<dim>>());
        LA::BlockVector base(intro.index_sets.system_partitioning,comm),direction(intro.index_sets.system_partitioning,comm);
        base=state;
        direction=0;
        const std::string perturbation=std::getenv("CBF_PERTURBATION") ? std::getenv("CBF_PERTURBATION") : "velocity";
        const bool bottom=setting("CBF_BOTTOM",0)!=0;
        const auto boundary=this->get_geometry_model().translate_symbolic_boundary_name_to_id(bottom ? "bottom" : "top");
        std::vector<types::global_dof_index> indices(fe.dofs_per_cell);
        for (const auto &cell : this->get_dof_handler().active_cell_iterators())if (cell->is_locally_owned())
            {
              cell->get_dof_indices(indices);
              for (unsigned int i=0; i<fe.dofs_per_cell; ++i)
                if (base.locally_owned_elements().is_element(indices[i]))
                  {
                    const auto component=fe.system_to_component_index(i).first;
                    const auto p=this->get_mapping().transform_unit_to_real_cell(cell,fe.get_unit_support_points()[i]);
                    if (perturbation=="velocity" && intro.component_masks.velocities[component])
                      direction(indices[i])=(component+1)*std::sin(numbers::PI*p[0])*std::sin(numbers::PI*p[dim-1]);
                    else if (perturbation=="pressure" && component==intro.component_indices.pressure)direction(indices[i])=spatial_direction(p);
                    else if (perturbation=="pressure shift" && component==intro.component_indices.pressure)direction(indices[i])=1;
                  }
            }
        direction.compress(VectorOperation::insert);
        this->get_current_constraints().set_zero(direction);
        const double exterior_above=topo.get_density_above(),exterior_below=topo.get_density_below();
        const auto refresh=[&]()
        {
          ParameterHandler parameters;
          aspect::Postprocess::DynamicTopography<dim>::declare_parameters(parameters);
          parameters.enter_subsection("Postprocess");
          parameters.enter_subsection("Dynamic topography");
          parameters.set("Density above",std::to_string(exterior_above+(mode=="exterior" && !bottom ? control : 0)));
          parameters.set("Density below",std::to_string(exterior_below+(mode=="exterior" && bottom ? control : 0)));
          parameters.set("Output surface","false");
          parameters.set("Output bottom","false");
          parameters.leave_subsection();
          parameters.leave_subsection();
          topo.parse_parameters(parameters);
          TableHandler temporary;
          pressures.execute(temporary);
          topo.execute(temporary);
        };
        const auto functional=[&](LA::BlockVector *seed)
        {
          QGauss<dim-1> quadrature(3);
          FEFaceValues<dim> face(this->get_mapping(),fe,quadrature,update_values|update_quadrature_points|update_JxW_values);
          std::vector<double> h(quadrature.size());
          double value=0;
          if (seed)
            {
              *seed=0;
              seed->compress(VectorOperation::insert);
              const types::global_dof_index index=0;
              const double zero=0;
              for (unsigned int b=0; b<seed->n_blocks(); ++b)seed->block(b).add(0,&index,&zero);
            }
          for (const auto &cell : this->get_dof_handler().active_cell_iterators())if (cell->is_locally_owned())
              for (const auto f : cell->face_indices())if (cell->at_boundary(f) && cell->face(f)->boundary_id()==boundary)
                  {
                    face.reinit(cell,f);
                    face[intro.extractors.temperature].get_function_values(topo.topography_vector(),h);
                    Vector<double> local(fe.dofs_per_cell);
                    for (unsigned int q=0; q<quadrature.size(); ++q)
                      {
                        const double target=.05+.1*std::sin(2*numbers::PI*face.quadrature_point(q)[0]);
                        const double residual=h[q]-target;
                        value+=.5*residual*residual*face.JxW(q);
                        if (seed)for (unsigned int i=0; i<fe.dofs_per_cell; ++i)local[i]+=residual*face[intro.extractors.temperature].value(i,q)*face.JxW(q);
                      }
                    if (seed)cell->distribute_local_to_global(local,*seed);
                  }
          if (seed)seed->compress(VectorOperation::add);
          return Utilities::MPI::sum(value,comm);
        };
        mode="";
        control=0;
        refresh();
        LA::BlockVector seed(intro.index_sets.system_partitioning,comm);
        const double J=functional(&seed);
        LA::BlockVector ghost_seed(intro.index_sets.system_partitioning,intro.index_sets.system_relevant_partitioning,comm);
        ghost_seed=seed;
        // Independent nodal denominator and pressure-mean seed. Each global
        // topography node is counted once by ownership, not once per face.
        const auto support_points=fe.base_element(intro.base_elements.temperature).get_unit_face_support_points();
        FEFaceValues<dim> support(this->get_mapping(),fe,Quadrature<dim-1>(support_points),update_values|update_gradients|update_quadrature_points);
        std::vector<types::global_dof_index> face_indices(fe.dofs_per_face);
        std::set<types::global_dof_index> counted;
        double pressure_weight=0,area=0;
        std::vector<double> h_support(support_points.size());
        for (const auto &cell : this->get_dof_handler().active_cell_iterators())if (cell->is_locally_owned())
            for (const auto f : cell->face_indices())if (cell->at_boundary(f) && cell->face(f)->boundary_id()==boundary)
                {
                  support.reinit(cell,f);
                  cell->face(f)->get_dof_indices(face_indices);
                  aspect::MaterialModel::MaterialModelInputs<dim> in(support,cell,intro,state);
                  aspect::MaterialModel::MaterialModelOutputs<dim> out(support.n_quadrature_points,intro.n_compositional_fields);
                  in.requested_properties=aspect::MaterialModel::MaterialProperties::density;
                  this->get_material_model().evaluate(in,out);
                  for (unsigned int i=0; i<face_indices.size(); ++i)
                    if (fe.face_system_to_component_index(i).first==intro.component_indices.temperature && seed.locally_owned_elements().is_element(face_indices[i]) && counted.insert(face_indices[i]).second)
                      {
                        const auto q=fe.face_system_to_component_index(i).second;
                        const auto p=support.quadrature_point(q);
                        const double ext=bottom ? topo.get_density_below() : topo.get_density_above();
                        pressure_weight+=ghost_seed(face_indices[i])/((out.densities[q]-ext)*this->get_gravity_model().gravity_vector(p).norm());
                      }
                  area+=cell->face(f)->measure();
                }
        area=Utilities::MPI::sum(area,comm);
        pressure_weight=Utilities::MPI::sum(pressure_weight,comm);
        LA::BlockVector legacy(intro.index_sets.system_partitioning,comm);
        legacy=0;
        legacy.compress(VectorOperation::insert);
        const types::global_dof_index zero_index=0;
        const double zero=0;
        for (unsigned int b=0; b<legacy.n_blocks(); ++b)legacy.block(b).add(0,&zero_index,&zero);
        // The legacy boundary operator has a negative-seed convention and
        // already includes algebraic pressure scaling. Do not silently use it
        // as a positive conservative objective seed.
        const bool legacy_checked=Utilities::MPI::n_mpi_processes(comm)==1 &&
                                  (perturbation=="velocity" || perturbation=="pressure" || perturbation=="pressure shift");
        if (legacy_checked)
          aspect::Adjoint::DynamicTopographyBoundaryOperator<dim>(sim).add_state_transpose(ghost_seed,area,pressure_weight,
              bottom ? topo.get_density_below() : topo.get_density_above(),legacy,
              bottom ? aspect::Postprocess::DynamicTopographyBoundary::cmb : aspect::Postprocess::DynamicTopographyBoundary::surface);
        LA::BlockVector algebraic_direction=direction;
        algebraic_direction.block(1)/=this->get_pressure_scaling();
        const double legacy_prediction=-(legacy*algebraic_direction);
        const auto paired=paired_cbf::evaluate(*this,direction,seed,bottom,bottom ? topo.get_density_below() : topo.get_density_above(),perturbation);
        const auto mutated_pair=paired_cbf::evaluate(*this,direction,seed,bottom,bottom ? topo.get_density_below() : topo.get_density_above(),perturbation,true);
        const auto production=aspect::Adjoint::ConservativeCBF<dim>(sim).apply(seed,
          bottom ? aspect::Postprocess::DynamicTopographyBoundary::cmb : aspect::Postprocess::DynamicTopographyBoundary::surface);
        double direct=0;
        for (const auto &cell : production.material)
          {
            for (unsigned int q=0;q<cell.volume_points.size();++q)
              {
                const auto p=cell.volume_points[q];
                if (perturbation=="eta")direct+=cell.viscosity[q]*spatial_direction(p);
                if (perturbation=="rho" || perturbation=="rho volume")direct+=cell.volume_density[q]*spatial_direction(p);
              }
            for (unsigned int q=0;q<cell.support_points.size();++q)
              if (perturbation=="rho" || perturbation=="rho support")direct+=cell.support_density[q]*spatial_direction(cell.support_points[q]);
          }
        const double production_vjp=production.physical_state_dual*direction+Utilities::MPI::sum(direct,comm)
          +(perturbation=="exterior" ? production.exterior_density_dual : 0);
        if (perturbation!="cell rho")AssertThrow(std::abs(production_vjp-paired.jvp)<1e-10,ExcMessage("Production positive CBF VJP differs from independent JVP."));
        std::vector<double> steps= {1e-3,2e-4,4e-5},fds;
        for (const double h : steps)
          {
            const auto sample=[&](const double epsilon)
            {
              LA::BlockVector trial=base;
              trial.add(epsilon,direction);
              state=trial;
              mode=perturbation;
              control=epsilon;
              refresh();
              return functional(nullptr);
            };
            fds.push_back((sample(h)-sample(-h))/(2*h));
          }
        mode="";
        control=0;
        state=base;
        refresh();
        if (Utilities::MPI::this_mpi_process(comm)==0)
          {
            std::ofstream out(this->get_output_directory()+"cbf_audit.json");
            out<<std::setprecision(17)<<"{\"objective\":"<<J<<",\"legacy_negative_seed_prediction\":"<<legacy_prediction<<",\"legacy_checked\":"<<(legacy_checked ? "true":"false")<<",\"pressure_weight\":"<<pressure_weight<<",\"omit_compressible_prediction\":"<<mutated_pair.vjp<<",\"production_vjp\":"<<production_vjp<<",\"production_trace_range\":"<<production.maximum_total_density_trace_range<<",\"production_support_nodes\":"<<production.unique_support_nodes<<",\"paired_jvp\":"<<paired.jvp<<",\"paired_vjp\":"<<paired.vjp<<",\"trace_range\":"<<paired.trace_range<<",\"ambiguous_trace_nodes\":"<<paired.ambiguous_nodes<<",\"min_active_mass\":"<<paired.min_active_mass<<",\"pressure_seed_sum\":"<<paired.pressure_seed_sum<<",\"steps\":[0.001,0.0002,0.00004],\"fd\":[";
            for (unsigned int i=0; i<fds.size(); ++i)out<<(i ? ",":"")<<fds[i];
            out<<"]}\n";
          }
        return {"CBF fixed-state audit",perturbation};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(Audit,"conservative CBF audit","Diagnostic only: actual CBF map and legacy pullback consistency; does not open a new objective.")
  template<int dim> void connect(aspect::SimulatorSignals<dim> &signals)
  {
    dealii::deal_II_exceptions::suppress_stacktrace_in_exceptions();
    signals.modify_pressure_scaling.connect([](double,double,double)
    {
      return setting("CBF_SCALE",2.3);
    });
  }
  ASPECT_REGISTER_SIGNALS_CONNECTOR(connect<2>,connect<3>)
}

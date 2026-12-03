/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef _aspect_native_normalization_audit_h
#define _aspect_native_normalization_audit_h
#include <aspect/adjoint/operators/stokes_adjoint_solver.h>
#include <deal.II/dofs/dof_tools.h>
#include <fstream>
#include <iomanip>
#include <cmath>

namespace discrete_graph
{
  /** Prototype transpose of an EXISTING forward state operation. This neither
   * changes the native forward discretization nor projects a Stokes RHS.
   * The current fixtures have continuous pressure and fixed uniform meshes.
   */
  template<int dim> class NativePressureNormalization : public aspect::SimulatorAccess<dim>
  {
    public:
      using Vector=aspect::LinearAlgebra::BlockVector;
      explicit NativePressureNormalization(aspect::Simulator<dim> &sim)
      {
        this->initialize_simulator(sim);
        AssertThrow(!this->get_parameters().use_locally_conservative_discretization && !this->get_parameters().include_melt_transport,
                    dealii::ExcMessage("Normalization prototype currently tests continuous, non-melt pressure."));
        mean=aspect::Adjoint::StokesAdjointSolver<dim>(sim).pressure_mean_functional();
        constant.reinit(this->introspection().index_sets.system_partitioning,this->get_mpi_communicator());
        constant=0;constant.block(this->introspection().block_indices.pressure)=1;
        AssertThrow(std::abs(mean*constant-1)<1e-12,dealii::ExcMessage("Native pressure mean does not preserve constants."));
      }
      Vector forward(const Vector &x) const
      {
        Vector ghost(this->introspection().index_sets.system_partitioning,this->introspection().index_sets.system_relevant_partitioning,this->get_mpi_communicator());
        ghost=x;this->normalize_pressure(ghost); // Actual unchanged Simulator implementation.
        auto result=x;result=ghost;return result;
      }
      Vector jvp(const Vector &v) const
      {auto result=v;auto correction=constant;correction*=mean*v;result-=correction;return result;}
      Vector vjp(const Vector &seed) const
      {auto result=seed;auto correction=mean;correction*=constant*seed;result-=correction;return result;}
      Vector affine_reference(const Vector &x) const
      {
        const double target=this->get_parameters().pressure_normalization=="surface" ? this->get_parameters().surface_pressure:0;
        auto result=x;auto correction=constant;correction*=target-mean*x;result+=correction;return result;
      }
      Vector mean,constant;
  };

  template<int dim> void audit_normalization(aspect::Simulator<dim> &sim,const aspect::SimulatorAccess<dim> &access)
  {
    using namespace dealii;
    NativePressureNormalization<dim> op(sim);
    using Vector=typename NativePressureNormalization<dim>::Vector;
    Vector x(access.introspection().index_sets.system_partitioning,access.get_mpi_communicator()),v=x,seed=x;
    x=0;v=0;seed=0;
    const auto &fe=access.get_fe();const auto &intro=access.introspection();
    std::vector<types::global_dof_index> indices(fe.dofs_per_cell);
    for(const auto &cell:access.get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())
      {
        cell->get_dof_indices(indices);
        for(unsigned int i=0;i<indices.size();++i)if(x.locally_owned_elements().is_element(indices[i]))
          {
            const auto component=fe.system_to_component_index(i).first;
            if(!intro.is_stokes_component(component))continue;
            const auto p=access.get_mapping().transform_unit_to_real_cell(cell,fe.get_unit_support_points()[i]);
            const double a=component+1;
            x(indices[i])=.7+.13*a*p[0]-.09*p[1]*p[dim-1]+std::sin(2*p[0]);
            v(indices[i])=.2*std::cos(a*p[1])+.11*p[0]*p[dim-1];
            seed(indices[i])=.3+.17*std::sin(a*p[0])+.07*p[dim-1];
          }
      }
    x.compress(VectorOperation::insert);v.compress(VectorOperation::insert);seed.compress(VectorOperation::insert);
    access.get_current_constraints().distribute(x);access.get_current_constraints().distribute(v);
    const auto actual=op.forward(x),reference=op.affine_reference(x),jvp=op.jvp(v),vjp=op.vjp(seed);
    auto difference=actual;difference-=reference;
    const double forward_error=difference.l2_norm(),lhs=seed*jvp,rhs=vjp*v;
    AssertThrow(forward_error<1e-11*(1+actual.l2_norm()),ExcMessage("Native normalization differs from independently assembled affine state map."));
    AssertThrow(std::abs(lhs-rhs)<1e-11*(1+std::abs(lhs)+std::abs(rhs)),ExcMessage("Native normalization transpose pairing failed."));
    double finite_error=0,finite_scalar_error=0;
    for(const double step:{1e-4,1e-6})
      {
        auto plus=x,minus=x,increment=v;increment*=step;plus+=increment;minus-=increment;
        auto fd=op.forward(plus);fd-=op.forward(minus);fd/=2*step;
        const double scalar_error=std::abs(seed*fd-rhs);
        fd-=jvp;finite_error=std::max(finite_error,fd.l2_norm());finite_scalar_error=std::max(finite_scalar_error,scalar_error);
        AssertThrow(fd.l2_norm()<1e-7*(1+jvp.l2_norm()),ExcMessage("Native normalization state JVP finite difference failed."));
        AssertThrow(scalar_error<1e-7*(1+std::abs(rhs)),ExcMessage("Native normalization VJP finite difference failed."));
      }
    double scaling_error=0;
    for(const double scale:{.1,2.3,10.0})
      {
        auto scaled_v=v,scaled_seed=seed;scaled_v.block(intro.block_indices.pressure)/=scale;scaled_seed.block(intro.block_indices.pressure)*=scale;
        const auto scaled_jvp=op.jvp(scaled_v),scaled_vjp=op.vjp(scaled_seed);
        scaling_error=std::max(scaling_error,std::abs(scaled_seed*scaled_jvp-lhs));
        scaling_error=std::max(scaling_error,std::abs(scaled_vjp*scaled_v-rhs));
      }
    AssertThrow(scaling_error<1e-10*(1+std::abs(lhs)+std::abs(rhs)),ExcMessage("Normalization pressure-coordinate scaling chain failed."));
    const double constant_pairing=op.constant*vjp;
    if(Utilities::MPI::this_mpi_process(access.get_mpi_communicator())==0)
      {
        std::ofstream out(access.get_output_directory()+"normalization-graph.json");out<<std::setprecision(17)
          <<"{\"native_forward_error\":"<<forward_error<<",\"dot_error\":"<<std::abs(lhs-rhs)<<",\"native_jvp_fd_error\":"<<finite_error<<",\"native_vjp_fd_error\":"<<finite_scalar_error<<",\"coordinate_scaling_error\":"<<scaling_error<<",\"constant_seed_pairing\":"<<constant_pairing<<",\"pairing\":"<<rhs<<",\"stokes_solver_map_validated\":false,\"checks_passed\":true}\n";
      }
  }
}
#endif

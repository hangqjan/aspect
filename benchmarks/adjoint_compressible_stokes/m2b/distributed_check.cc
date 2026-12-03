/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/operators/stokes_adjoint_solver.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator.h>
#include <fstream>
#include <iomanip>
#include <cstdlib>

namespace
{
  template <int dim>
  class Check : public aspect::Postprocess::Interface<dim>,public aspect::SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(dealii::TableHandler &) override
      {
        using namespace dealii;
        namespace LA=aspect::LinearAlgebra;
        const auto &intro=this->introspection();
        const auto &fe=this->get_fe();
        const auto comm=this->get_mpi_communicator();
        aspect::Adjoint::StokesAdjointSolver<dim> solver(const_cast<aspect::Simulator<dim>&>(this->get_simulator()));
        const auto view=solver.assembled_linearization();
        const auto nv=view.matrix.block(0,0).m(),np=view.matrix.block(1,1).m();
        LA::BlockVector seed(intro.index_sets.system_partitioning,comm),mean(intro.index_sets.system_partitioning,comm),answer;
        mean=solver.pressure_mean_functional();
        seed=0;
        std::vector<types::global_dof_index> indices(fe.dofs_per_cell);
        for (const auto &cell : this->get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              cell->get_dof_indices(indices);
              for (unsigned int i=0; i<fe.dofs_per_cell; ++i)
                if (indices[i]<nv+np && this->get_dof_handler().locally_owned_dofs().is_element(indices[i]) && !view.constraints.is_constrained(indices[i]))
                  {
                    const auto p=this->get_mapping().transform_unit_to_real_cell(cell,fe.get_unit_support_points()[i]);
                    const unsigned int c=fe.system_to_component_index(i).first;
                    seed(indices[i])=std::sin(.3+.4*c+p[0]+1.7*p[dim-1])*(indices[i]>=nv ? view.pressure_scaling : 1);
                  }
            }
        seed.compress(VectorOperation::insert);
        const auto setting=std::getenv("M2B_SEED");
        const std::string mode=setting ? setting : "raw";
        if (mode=="velocity")seed.block(1)=0;
        else if (mode=="gauge invariant")
          seed.block(1).add(-seed.block(1).mean_value()*seed.block(1).size(),mean.block(1));
        LA::BlockVector primal_owned(intro.index_sets.system_partitioning,comm);
        primal_owned=this->get_solution();
        const double primal_before=primal_owned.l2_norm(),rhs_before=view.right_hand_side.l2_norm();
        double matrix_before=0;
        for (unsigned int b=0; b<2; ++b)for (unsigned int c=0; c<2; ++c)matrix_before+=view.matrix.block(b,c).frobenius_norm();
        const auto result=solver.solve_conservative_transpose(seed,mean,answer,1e-10);
        const double accepted_norm=answer.l2_norm();
        const auto rejected=[&](const LA::BlockVector &input,const LA::BlockVector &gauge,const double tolerance)
        {
          bool caught=false;
          try
            {
              solver.solve_conservative_transpose(input,gauge,answer,tolerance);
            }
          catch (const dealii::ExceptionBase &)
            {
              caught=true;
            }
          AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(caught),comm)==1 && answer.l2_norm()==accepted_norm,
                      ExcMessage("M2b invalid input did not reject atomically on all ranks."));
        };
        rejected(seed,mean,0);
        LA::BlockVector wrong_mean=mean;
        wrong_mean.block(1)*=2;
        rejected(seed,wrong_mean,1e-10);
        LA::BlockVector bad_seed=seed;
        bad_seed.compress(VectorOperation::insert);
        const types::global_dof_index bad_index=0;
        const double nan=std::numeric_limits<double>::quiet_NaN();
        bad_seed.block(0).set(view.partitioning[0].is_element(0) ? 1 : 0,&bad_index,&nan);
        bad_seed.compress(VectorOperation::insert);
        rejected(bad_seed,mean,1e-10);
        LA::BlockVector zero=seed,zero_result;
        zero=0;
        const auto zero_report=solver.solve_conservative_transpose(zero,mean,zero_result);
        AssertThrow(zero_result.l2_norm()==0 && zero_report.iterations==0,ExcMessage("M2b zero seed is not zero."));
        double matrix_after=0;
        for (unsigned int b=0; b<2; ++b)for (unsigned int c=0; c<2; ++c)matrix_after+=view.matrix.block(b,c).frobenius_norm();
        primal_owned=this->get_solution();
        AssertThrow(primal_before==primal_owned.l2_norm() && rhs_before==view.right_hand_side.l2_norm()
                    && matrix_before==matrix_after,ExcMessage("M2b modified primal state/matrix/RHS."));
        std::vector<double> flat_seed(nv+np),flat_mean(nv+np),flat_answer(nv+np);
        for (unsigned int b=0; b<2; ++b)for (const auto i : view.partitioning[b])
            {
              flat_seed[(b ? nv : 0)+i]=seed.block(b)[i];
              flat_mean[(b ? nv : 0)+i]=mean.block(b)[i];
              flat_answer[(b ? nv : 0)+i]=answer.block(b)[i];
            }
        const auto sum=[&](std::vector<double> &v)
        {
          std::vector<double> global(v.size());
          Utilities::MPI::sum(v,comm,global);
          v.swap(global);
        };
        sum(flat_seed);
        sum(flat_mean);
        sum(flat_answer);
        if (Utilities::MPI::this_mpi_process(comm)==0)
          {
            std::ofstream out(this->get_output_directory()+"m2b.json");
            out<<std::setprecision(17)<<"{\"iterations\":"<<result.iterations<<",\"estimated_residual\":"<<result.estimated_residual
               <<",\"true_residual\":"<<result.true_residual<<",\"tolerance\":"<<result.requested_tolerance
               <<",\"multiplier\":"<<result.gauge_multiplier<<",\"restarts\":"<<result.true_residual_restarts;
            for (const auto &entry : std::vector<std::pair<std::string,std::vector<double>>> {{"seed",flat_seed},{"mean",flat_mean},{"answer",flat_answer}})
            {
              out<<",\""<<entry.first<<"\":[";
              for (unsigned int i=0; i<entry.second.size(); ++i)out<<(i ? "," : "")<<entry.second[i];
              out<<"]";
            }
            out<<"}\n";
          }
        return {"Distributed conservative transpose",std::to_string(result.iterations)+" iterations"};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(Check,"conservative distributed transpose checks","Internal M2b actual gauged inverse audit.")
}

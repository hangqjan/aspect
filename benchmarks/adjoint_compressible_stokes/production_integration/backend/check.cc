/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/operators/stokes_adjoint_solver.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator.h>
#include <fstream>
#include <limits>
#include <cstdlib>
#include <sstream>

namespace
{
  using namespace dealii;
  namespace LA=aspect::LinearAlgebra;
  template<int dim> class BackendCheck : public aspect::Postprocess::Interface<dim>,public aspect::SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        deal_II_exceptions::suppress_stacktrace_in_exceptions();
        auto &sim=const_cast<aspect::Simulator<dim>&>(this->get_simulator());
        aspect::Adjoint::StokesAdjointSolver<dim> backend(sim);
        const auto view=backend.assembled_linearization();
        const auto owned=[&](){return LA::BlockVector(this->introspection().index_sets.system_partitioning,this->get_mpi_communicator());};
        auto rhs=owned(),mean=backend.pressure_mean_functional(),output=owned();
        rhs=0;output=3;const auto sentinel=output;
        auto state_before=owned(),rhs_before=owned(),matrix_before=owned(),matrix_after=owned();
        state_before=this->get_solution();rhs_before=view.right_hand_side;
        view.matrix.vmult(matrix_before,sentinel);
        unsigned int rejected=0;
        const auto reject=[&](const auto &seed,const auto &gauge,const std::string &message)
        {
          bool caught=false;std::string actual_error;
          try {backend.solve_serial_conservative_transpose(seed,gauge,output);}
          catch(const ExceptionBase &error)
            {
              std::istringstream words(error.what());std::string word;
              while(words>>word)actual_error+=word+" ";
              caught=actual_error.find(message)!=std::string::npos;
            }
          AssertThrow(caught,ExcMessage("Backend did not reject the expected invalid input: "+message+"; actual exception: "+actual_error));
          auto difference=output;difference-=sentinel;
          AssertThrow(difference.l2_norm()==0,ExcMessage("Failed backend call modified caller output."));
          ++rejected;
        };
        const bool size_case=std::getenv("BACKEND_EXPECT_SIZE_GUARD")!=nullptr;
        unsigned int actual_free_dofs=0;
        for(types::global_dof_index i=0;i<view.matrix.block(0,0).m()+view.matrix.block(1,1).m();++i)
          if(!view.constraints.is_constrained(i))++actual_free_dofs;
        AssertThrow(size_case ? actual_free_dofs>3500:actual_free_dofs<=3500,
                    ExcMessage("Backend size fixture is on the wrong side of its bound."));
        aspect::Adjoint::SerialStokesTransposeDiagnostics diagnostics;
        if(size_case)
          reject(rhs,mean,"3500 free-DoF memory guard");
        else
          {
            LA::BlockVector empty;reject(empty,mean,"owned full-system");
            auto wrong_mean=mean;wrong_mean*=2;reject(rhs,wrong_mean,"preserve constant pressure");
            auto nonfinite=rhs;nonfinite.block(0)[0]=std::numeric_limits<double>::quiet_NaN();
            reject(nonfinite,mean,"finite Stokes-only seed");
            auto advected=rhs;advected.block(2)[0]=1;reject(advected,mean,"finite Stokes-only seed");
            auto constrained=rhs;bool found=false;
            const auto nv=view.matrix.block(0,0).m();
            for(const auto &line:view.constraints.get_lines())if(line.index<nv)
              {constrained(line.index)=1;found=true;break;}
            AssertThrow(found,ExcMessage("Expected a velocity Dirichlet constraint in the fixture."));
            reject(constrained,mean,"already condensed seed");
            diagnostics=backend.solve_serial_conservative_transpose(rhs,mean,output);
            AssertThrow(output.l2_norm()==0 && diagnostics.augmented_true_residual==0
                        && diagnostics.raw_true_residual==0 && diagnostics.gauge_multiplier==0,
                        ExcMessage("Zero seed backend invariant failed."));
          }
        auto state_after=owned(),rhs_after=owned();state_after=this->get_solution();rhs_after=view.right_hand_side;
        state_after-=state_before;rhs_after-=rhs_before;
        view.matrix.vmult(matrix_after,sentinel);matrix_after-=matrix_before;
        AssertThrow(state_after.l2_norm()==0 && rhs_after.l2_norm()==0 && matrix_after.l2_norm()==0,
                    ExcMessage("Backend modified primal state, RHS or matrix action."));
        std::ofstream out(this->get_output_directory()+"backend-api.json");
        out<<"{\"checks_passed\":true,\"size_guard_case\":"<<(size_case ? "true":"false")
           <<",\"rejections\":"<<rejected<<",\"free_dofs\":"<<actual_free_dofs
           <<",\"state_error\":0,\"rhs_error\":0,\"matrix_action_error\":0}\n";
        return {"Serial transpose integration","API, size and primal-state checks passed"};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(BackendCheck,"serial transpose integration audit","Bounded serial backend ownership, error and cache checks.")
}

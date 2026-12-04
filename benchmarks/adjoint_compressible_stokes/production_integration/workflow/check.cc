/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/core/instantaneous_stokes_workflow.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator.h>
#include <fstream>

namespace
{
  using namespace dealii;
  namespace LA=aspect::LinearAlgebra;
  template<int dim> class CaptureCheck : public aspect::Postprocess::Interface<dim>,public aspect::SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        deal_II_exceptions::suppress_stacktrace_in_exceptions();
        auto &sim=const_cast<aspect::Simulator<dim>&>(this->get_simulator());
        const auto owned=[&](){return LA::BlockVector(this->introspection().index_sets.system_partitioning,this->get_mpi_communicator());};
        auto state=owned(),rhs=owned(),action_before=owned(),action_after=owned();
        state=this->get_solution();rhs=aspect::Adjoint::StokesAdjointSolver<dim>(sim).assembled_linearization().right_hand_side;
        auto seed=owned();seed=0;
        this->get_system_matrix().vmult(action_before,state);
        auto &signal=this->get_signals().post_stokes_solver;
        const auto original_slots=signal.num_slots();
        unsigned int rejected=0;
        const auto reject=[&](const auto &operation,const std::string &message)
        {
          bool caught=false;
          try {operation();}
          catch(const ExceptionBase &e){caught=std::string(e.what()).find(message)!=std::string::npos;}
          AssertThrow(caught,ExcMessage("Capture fixture did not reject "+message));++rejected;
        };
        for(unsigned int cycle=0;cycle<3;++cycle)
          {
            aspect::Adjoint::InstantaneousStokesStateCapture<dim> capture(sim);
            AssertThrow(signal.num_slots()==original_slots+1 && !capture.ready(),ExcMessage("Capture connection ownership failed."));
            reject([&](){capture.before_normalization();},"capture is missing");
            LA::BlockVector empty;
            reject([&](){capture.arm(empty);},"finite owned");
            capture.arm(state);
            reject([&](){aspect::Adjoint::InstantaneousStokesWorkflow<dim>::evaluate_prepared_conservative_state(sim,capture,seed,{},true);},"capture is missing");
            // Deliberate test-only signal injection exercises observer metadata
            // and lifetime. It is not a native pre-normalization reference.
            SolverControl failed(1,1e-8);failed.check(1,1);
            signal(*this,0,0,failed,failed);
            AssertThrow(!capture.ready() && capture.accepted_snapshots()==0,ExcMessage("Failed signal promoted a ready frame."));
            capture.arm(state);
            SolverControl accepted(1,1e-8);accepted.check(0,0);
            signal(*this,0,0,failed,accepted);
            AssertThrow(capture.ready() && capture.accepted_snapshots()==1,ExcMessage("Accepted signal was not captured."));
            auto difference=capture.before_normalization();difference-=state;
            AssertThrow(difference.l2_norm()==0,ExcMessage("Capture changed its owned state copy."));
            signal(*this,0,0,failed,accepted);
            AssertThrow(capture.accepted_snapshots()==1,ExcMessage("One-shot capture was overwritten by a later solve."));
            capture.disarm();
            reject([&](){capture.initial_denormalized();},"capture is missing");
          }
        AssertThrow(signal.num_slots()==original_slots,ExcMessage("Capture destruction leaked signal slots."));
        auto state_after=owned(),rhs_after=owned();state_after=this->get_solution();rhs_after=aspect::Adjoint::StokesAdjointSolver<dim>(sim).assembled_linearization().right_hand_side;
        state_after-=state;rhs_after-=rhs;
        this->get_system_matrix().vmult(action_after,state);action_after-=action_before;
        AssertThrow(state_after.l2_norm()==0 && rhs_after.l2_norm()==0 && action_after.l2_norm()==0,
                    ExcMessage("Capture audit modified primal state/RHS/matrix action."));
        std::ofstream out(this->get_output_directory()+"capture-api.json");
        out<<"{\"checks_passed\":true,\"cycles\":3,\"rejections\":"<<rejected<<",\"signal_slots_preserved\":true,\"primal_state_error\":0,\"rhs_error\":0,\"matrix_action_error\":0}\n";
        return {"Prepared capture lifecycle","one-shot, failure and ownership checks passed"};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(CaptureCheck,"prepared workflow integration audit","Capture lifecycle test with explicit synthetic signal metadata.")
}

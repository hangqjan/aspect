/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later.
 * Test-only callback-order, rollback and export-state qualification. */
#include <aspect/adjoint/core/manager.h>
#include <aspect/adjoint/optimization/material_parameter_control.h>
#include <aspect/postprocess/interface.h>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>

namespace
{
  using namespace dealii;
  template<int dim> class TransactionAudit : public aspect::Postprocess::Interface<dim>,public aspect::SimulatorAccess<dim>
  {
    public:
      std::list<std::string> required_other_postprocessors() const override {return {};}
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        auto &manager=const_cast<aspect::Adjoint::Manager<dim>&>(this->get_adjoint_manager());
        const auto &control=dynamic_cast<const aspect::Adjoint::MaterialParameterControl<dim>&>(this->get_material_model());
        const auto original=control.parameters();auto other=original;other[0]+=.01;
        aspect::LinearAlgebra::BlockVector initial;initial=this->get_solution();
        const auto check=[&]()
        {
          auto delta=initial;delta-=this->get_solution();
          AssertThrow(delta.l2_norm()==0 && control.parameters()==original,ExcMessage("Material evaluation leaked Simulator or control state."));
        };
        const auto a=manager.evaluate_native_material_parameters(original);check();
        manager.evaluate_native_material_parameters(other);check();
        const auto repeat=manager.evaluate_native_material_parameters(original);check();
        AssertThrow(a==repeat,ExcMessage("A/B/A material evaluation depends on callback order."));
        unsigned int rejected=0;
        for(unsigned int i=0;i<3;++i)
          {
            auto invalid=original;
            if(i==0)invalid.push_back(0);
            else if(i==1)invalid[0]=std::numeric_limits<double>::quiet_NaN();
            else invalid[0]=.6; // Provider rejects atomically before mutation.
            try{manager.evaluate_native_material_parameters(invalid);}
            catch(const std::exception &){++rejected;}
            check();
          }
        AssertThrow(rejected==3,ExcMessage("Invalid material evaluations were not rejected."));
        const auto after_failure=manager.evaluate_native_material_parameters(original);check();
        AssertThrow(a==after_failure,ExcMessage("Failed material evaluation changed a later value/gradient."));
        // Refresh typed output at the original final material parameters.
        manager.evaluate_native_material_parameters(original,true);
        std::ofstream output(this->get_output_directory()+"material_transaction_audit.json");
        output<<"{\"passed\":true,\"invalid_inputs\":"<<rejected<<",\"aba_bitwise_equal\":true,\"state_restore_exact\":true}\n";
        return {"Material transaction audit","A/B/A and exception rollback passed"};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(TransactionAudit,"material transaction audit","Test-only control rollback and deterministic callback replay audit.")
}

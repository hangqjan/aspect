/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef _aspect_adjoint_visco_plastic_control_h
#define _aspect_adjoint_visco_plastic_control_h

#include <aspect/material_model/visco_plastic.h>
#include <aspect/material_model/rheology/visco_plastic_vjp.h>
#include <set>

namespace aspect
{
  namespace MaterialModel
  {
    /** One transaction on the parsed material arrays. All coordinates refer
     * to the unperturbed input model. Only commit the final accepted solve. */
    template <int dim>
    class ViscoPlasticControl
    {
      using D = ViscoPlasticDerivatives<dim>;
      struct Entry
      {
        unsigned int composition, parameter;
        double *field;
        double original, trial, chain;
      };
      std::vector<Entry> entries;
      bool committed = false;

      public:
        ViscoPlasticControl(ViscoPlastic<dim> &model, std::vector<std::string> compositions,
                            const std::vector<std::string> &names, const std::vector<double> &x)
        {
          compositions.insert(compositions.begin(),"background");
          auto &r = *model.rheology;
          AssertThrow(r.use_sacado_derivatives && !model.use_dominant_phase_for_viscosity &&
                      r.viscous_flow_law==Rheology::ViscoPlastic<dim>::composite &&
                      !names.empty() && names.size()==x.size(),
                      ExcMessage("Visco Plastic controls require composite creep, sacado sfad and matching coordinates."));
          auto &dp = r.drucker_prager_plasticity;
          auto &diff = r.diffusion_creep;
          auto &disl = r.dislocation_creep;
          const std::array<std::vector<double> *,D::count> fields =
          {{&dp.cohesions,&dp.angles_internal_friction,&diff.prefactors,&diff.activation_energies,
            &diff.activation_volumes,&disl.prefactors,&disl.activation_energies,&disl.activation_volumes}};
          const std::array<std::string,D::count> keys =
          {{"C","phi","diff_A","diff_E","diff_V","disl_A","disl_E","disl_V"}};
          const std::array<double,D::count> scale = {{1e7,5,0,3000,1e-5,0,3000,1e-5}};
          std::set<std::string> seen;
          for (unsigned int i=0; i<x.size(); ++i)
            {
              const auto split = names[i].find(':');
              const auto c = std::find(compositions.begin(),compositions.end(),names[i].substr(0,split));
              const auto key = names[i].substr(split+1);
              const bool log_cohesion = key=="log_C";
              const auto k = std::find(keys.begin(),keys.end(),log_cohesion ? "C" : key);
              AssertThrow(split!=std::string::npos && c!=compositions.end() && k!=keys.end() &&
                          seen.insert(*c+":"+*k).second && std::isfinite(x[i]),
                          ExcMessage("Invalid or repeated Visco Plastic control "+names[i]));
              const unsigned int j = c-compositions.begin(), p = k-keys.begin();
              AssertThrow(fields[p]->size()==compositions.size(),ExcMessage("Expected one phase per composition."));
              double &field = fields[p]->at(j);
              // Stored angles are radians. The material VJP already returns
              // a derivative per degree, hence its coordinate factor is 5.
              const double units = p==D::friction_degrees ? constants::degree_to_radians : 1.;
              const bool logarithmic = log_cohesion || scale[p]==0;
              const double trial = logarithmic ? field*std::exp(x[i]) : field+units*scale[p]*x[i];
              AssertThrow(std::isfinite(trial) && trial>=0 && (!logarithmic || trial>0) &&
                          (p!=D::friction_degrees || trial<=90*units),
                          ExcMessage("Control outside physical domain. Set tighter bounds for "+names[i]));
              entries.push_back({j,p,&field,field,trial,logarithmic ? trial : scale[p]});
            }
          for (const auto &entry : entries)
            *entry.field = entry.trial;
        }

        ViscoPlasticControl(const ViscoPlasticControl &) = delete;
        ViscoPlasticControl &operator=(const ViscoPlasticControl &) = delete;

        ~ViscoPlasticControl()
        {
          if (!committed)
            for (const auto &entry : entries)
              *entry.field = entry.original;
        }

        void commit() {committed = true;}

        void accumulate(const typename D::Dual &dual, std::vector<double> &gradient) const
        {
          for (unsigned int i=0; i<entries.size(); ++i)
            {
              const auto &e = entries[i];
              gradient.at(i) += e.chain*dual.parameters.at(e.composition)[e.parameter];
            }
        }
    };
  }
}
#endif

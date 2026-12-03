/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef _aspect_volume_loss_audit_h
#define _aspect_volume_loss_audit_h
#include <aspect/adjoint/operators/density_geoid_operator.h>
#include <aspect/adjoint/operators/q1_density_control.h>
#include <aspect/postprocess/geoid_harmonics.h>
#include <fstream>
#include <iomanip>
#include <cmath>

namespace discrete_graph
{
  /** Nonzero coefficient-loss seed and observation-only Taylor test. The test
   * density law is explicitly independent of Stokes state. This does not claim
   * an enabled production workflow or a primal re-solve at each perturbation.
   */
  template<int dim,class Material>
  void audit_volume_loss(const aspect::SimulatorAccess<dim> &access,
                         const aspect::Simulator<dim> &sim,
                         const aspect::Adjoint::Q1DensityControl<dim> &space,
                         const aspect::LinearAlgebra::Vector &ghost_direction)
  {
    using namespace dealii;
    using Coefficients=aspect::Postprocess::SphericalHarmonicCoefficients;
    struct Reset{double original=Material::epsilon;~Reset(){Material::epsilon=original;}} reset;
    Material::epsilon=0;
    const auto baseline=aspect::Postprocess::compute_density_geoid_harmonics(access,2,4,1,1);
    Coefficients observed(2,4),seed(2,4);
    for(unsigned int l=2;l<=4;++l)for(unsigned int m=0;m<=l;++m)
      {
        const auto i=observed.coefficient_index(l,m);
        observed.cosine(i)=.03*std::cos(i+1.0)*aspect::constants::big_g;
        observed.sine(i)=m==0 ? 0:.02*std::sin(i+1.0)*aspect::constants::big_g;
        const double weight=1+.1*i;
        seed.cosine(i)=weight*(baseline.cosine(i)-observed.cosine(i))/(aspect::constants::big_g*aspect::constants::big_g);
        seed.sine(i)=weight*(baseline.sine(i)-observed.sine(i))/(aspect::constants::big_g*aspect::constants::big_g);
      }
    const auto loss=[&](double epsilon)
    {
      Material::epsilon=epsilon;
      const auto coefficients=aspect::Postprocess::compute_density_geoid_harmonics(access,2,4,1,1);
      double value=0;
      for(unsigned int i=0;i<coefficients.size();++i)
        {
          const double c=(coefficients.cosine(i)-observed.cosine(i))/aspect::constants::big_g;
          const double s=(coefficients.sine(i)-observed.sine(i))/aspect::constants::big_g;
          value+=.5*(1+.1*i)*(c*c+s*s);
        }
      return value;
    };
    auto dual=space.vector();dual=0;dual.compress(VectorOperation::insert);
    const types::global_dof_index zero_index=0;const double zero=0;dual.add(0,&zero_index,&zero);
    aspect::Adjoint::DensityGeoidOperator<dim>(sim).for_each_density_covector(seed,1,1,
      [&](const auto &cell,const auto &points,const auto &samples){space.add_volume_samples(cell,points,samples,dual);});
    dual.compress(VectorOperation::add);
    auto direction=space.vector();direction=ghost_direction;
    const double prediction=dual*direction,base=loss(0);
    std::vector<double> errors,rates,fd_errors;
    for(const double step:{.1,.05,.025})
      {
        const double plus=loss(step),minus=loss(-step),fd=(plus-minus)/(2*step);
        errors.push_back(std::abs(plus-base-step*prediction));fd_errors.push_back(std::abs(fd-prediction));
        AssertThrow(std::abs(fd-prediction)<1e-10*(1+std::abs(prediction)),ExcMessage("Native volume coefficient-loss VJP finite difference failed."));
      }
    for(unsigned int i=0;i+1<errors.size();++i)
      if(errors[i+1]>1e-13)
        {rates.push_back(std::log(errors[i]/errors[i+1])/std::log(2.0));AssertThrow(std::abs(rates.back()-2)<.01,ExcMessage("Volume observation-only Taylor order is not quadratic."));}
    if(Utilities::MPI::this_mpi_process(access.get_mpi_communicator())==0)
      {
        std::ofstream out(access.get_output_directory()+"volume-loss.json");out<<std::setprecision(17)<<"{\"objective\":"<<base<<",\"prediction\":"<<prediction<<",\"fd_errors\":[";
        for(unsigned int i=0;i<fd_errors.size();++i)out<<(i ? ",":"")<<fd_errors[i];
        out<<"],\"taylor_rates\":[";for(unsigned int i=0;i<rates.size();++i)out<<(i ? ",":"")<<rates[i];
        out<<"],\"nonzero_observations\":true,\"density_law_state_independent\":true,\"full_primal_resolve_performed\":false,\"production_workflow_enabled\":false}\n";
      }
  }
}
#endif

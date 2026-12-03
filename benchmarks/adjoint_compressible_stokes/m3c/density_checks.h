/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef _aspect_shell_density_checks_h
#define _aspect_shell_density_checks_h
#include <aspect/adjoint/operators/density_geoid_operator.h>
#include <aspect/adjoint/operators/q1_density_control.h>
#include <aspect/postprocess/geoid_harmonics.h>
#include <deal.II/dofs/dof_tools.h>
#include <sstream>
#include <fstream>
#include <iomanip>
#include <cmath>

namespace shell_checks
{
  template<int dim,class Material>
  void run(const aspect::SimulatorAccess<dim> &access,const aspect::Simulator<dim> &sim,
           const aspect::Adjoint::Q1DensityControl<dim> &space)
  {
    using namespace dealii;
    namespace LA=aspect::LinearAlgebra;
    using Coefficients=aspect::Postprocess::SphericalHarmonicCoefficients;
    struct Reset
    {
      const LA::Vector *original=Material::direction;
      double epsilon=Material::epsilon;
      ~Reset(){Material::direction=original;Material::epsilon=epsilon;}
    } reset;
    const auto points=DoFTools::map_dofs_to_support_points(access.get_mapping(),space.dof_handler());
    std::ostringstream data;data<<std::setprecision(17)<<"{\"checks_passed\":true,\"cases\":[";
    unsigned int count=0;
    for(unsigned int context=0;context<3;++context)
      {
        const unsigned int lo=context==0 ? 0:2,hi=context==0 ? 0:(context==1 ? 2:4);
        const double radius=context==1 ? 1.3:1,gravity=context==1 ? 2.7:1;
        Coefficients seed(lo,hi);
        for(unsigned int i=0;i<seed.size();++i)
          {seed.cosine(i)=(.2+.013*i)/aspect::constants::big_g;seed.sine(i)=(-.1+.017*i)/aspect::constants::big_g;}
        auto dual=space.vector();dual=0;dual.compress(VectorOperation::insert);
        const types::global_dof_index zero_index=0;const double zero=0;dual.add(0,&zero_index,&zero);
        aspect::Adjoint::DensityGeoidOperator<dim>(sim).for_each_density_covector(seed,radius,gravity,
          [&](const auto &cell,const auto &points,const auto &samples){space.add_volume_samples(cell,points,samples,dual);});
        dual.compress(VectorOperation::add);
        for(const std::string kind:{"constant","boundary","interior","random"})
          {
            auto direction=space.vector();
            for(const auto i:space.owned())
              {
                const auto &p=points.at(i);const double r=p.norm();
                const bool boundary=std::abs(r-.5)<1e-10 || std::abs(r-1)<1e-10;
                double value=std::sin(11*p[0])+std::cos(7*p[1])+.2*std::sin(9*p[dim-1]);
                if(kind=="constant")value=1;
                if((kind=="boundary" && !boundary) || (kind=="interior" && boundary))value=0;
                direction[i]=value;
              }
            direction.compress(VectorOperation::insert);
            AssertThrow(direction.l2_norm()>1e-12,ExcMessage("Vacuous shell Q1 control direction."));
            auto ghost=space.ghosted(direction);Material::direction=&ghost;
            const auto functional=[&](double epsilon)
            {
              Material::epsilon=epsilon;
              const auto forward=aspect::Postprocess::compute_density_geoid_harmonics(access,lo,hi,radius,gravity);
              double result=0;
              for(unsigned int i=0;i<seed.size();++i)result+=seed.cosine(i)*forward.cosine(i)+seed.sine(i)*forward.sine(i);
              return result;
            };
            const double fd=(functional(1e-4)-functional(-1e-4))/2e-4,prediction=dual*direction;
            AssertThrow(std::abs(fd-prediction)<1e-8*(1+std::abs(prediction)),ExcMessage("Extended native geoid/Q1 sample pullback FD failed."));
            data<<(count++ ? ",":"")<<"{\"direction\":\""<<kind<<"\",\"minimum_degree\":"<<lo<<",\"maximum_degree\":"<<hi<<",\"radius\":"<<radius<<",\"gravity\":"<<gravity<<",\"prediction\":"<<prediction<<",\"fd\":"<<fd<<",\"error\":"<<std::abs(fd-prediction)<<"}";
            Material::direction=reset.original;Material::epsilon=reset.epsilon;
          }
      }
    data<<"]}\n";
    if(Utilities::MPI::this_mpi_process(access.get_mpi_communicator())==0)
      {std::ofstream out(access.get_output_directory()+"density-extended.json");out<<data.str();}
  }
}
#endif

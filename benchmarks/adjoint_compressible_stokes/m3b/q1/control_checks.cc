/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/operators/q1_density_control.h>
#include <aspect/postprocess/interface.h>
#include <deal.II/dofs/dof_tools.h>
#include <fstream>
#include <iomanip>
namespace
{
  template<int dim> class Check : public aspect::Postprocess::Interface<dim>,public aspect::SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(dealii::TableHandler &) override
      {
        using namespace dealii;namespace LA=aspect::LinearAlgebra;
        aspect::Adjoint::Q1DensityControl<dim> space(this->get_simulator());
        const auto comm=this->get_mpi_communicator();const auto &fe=this->get_fe();
        auto input=space.vector(),volume_dual=space.vector(),boundary_dual=space.vector(),ones=space.vector();
        input=0;ones=1;ones.compress(VectorOperation::insert);
        const auto coordinates=DoFTools::map_dofs_to_support_points(this->get_mapping(),space.dof_handler());
        for(const auto i:space.owned())
          {
            const auto &p=coordinates.at(i);input[i]=.6+.3*std::sin(3*p[0]+.7*p[dim-1]);
          }
        input.compress(VectorOperation::insert);const auto ghost=space.ghosted(input);
        const auto start=[&](auto &v){v=0;v.compress(VectorOperation::insert);const types::global_dof_index i=0;const double z=0;v.add(0,&i,&z);};start(volume_dual);start(boundary_dual);
        QGauss<dim> quadrature(2);QGaussLobatto<dim-1> boundary_quadrature(3);
        FEValues<dim> volume(this->get_mapping(),fe,quadrature,update_quadrature_points|update_JxW_values);
        FEFaceValues<dim> face(this->get_mapping(),fe,boundary_quadrature,update_quadrature_points|update_JxW_values);
        double volume_pairing=0,boundary_pairing=0;
        for(const auto &cell:this->get_dof_handler().active_cell_iterators())if(cell->is_locally_owned())
          {
            volume.reinit(cell);const auto samples=space.sample(cell,volume.get_quadrature_points(),ghost);std::vector<double> seeds(samples.size());
            for(unsigned int q=0;q<samples.size();++q){seeds[q]=std::sin(1+volume.quadrature_point(q)[0])*volume.JxW(q);volume_pairing+=samples[q]*seeds[q];}
            space.add_volume_samples(cell,volume.get_quadrature_points(),seeds,volume_dual);
            for(const auto f:cell->face_indices())if(cell->at_boundary(f))
              {
                face.reinit(cell,f);const auto boundary_samples=space.sample(cell,face.get_quadrature_points(),ghost);seeds.resize(boundary_samples.size());
                for(unsigned int q=0;q<seeds.size();++q){seeds[q]=(.4+face.quadrature_point(q)[dim-1])*face.JxW(q);boundary_pairing+=seeds[q]*boundary_samples[q];}
                space.add_boundary_samples(cell,face.get_quadrature_points(),seeds,boundary_dual);
              }
          }
        volume_dual.compress(VectorOperation::add);boundary_dual.compress(VectorOperation::add);
        volume_pairing=Utilities::MPI::sum(volume_pairing,comm);boundary_pairing=Utilities::MPI::sum(boundary_pairing,comm);
        const double volume_error=std::abs(volume_dual*input-volume_pairing),boundary_error=std::abs(boundary_dual*input-boundary_pairing);
        auto total=volume_dual;total+=boundary_dual;const auto riesz=space.riesz(total);auto residual=space.vector();space.mass_vmult(residual,riesz);residual-=total;
        auto mass_ones=space.vector();space.mass_vmult(mass_ones,ones);
        const double volume_identity=std::abs(ones*mass_ones-this->get_volume());
        const double riesz_error=residual.l2_norm()/total.l2_norm();
        AssertThrow(volume_error<1e-12 && boundary_error<1e-12 && riesz_error<2e-12 && volume_identity<1e-12,ExcMessage("Independent Q1 density sampling/pullback/mass test failed."));
        const auto rank=Utilities::MPI::this_mpi_process(comm);std::ofstream csv(this->get_output_directory()+"q1-rank"+std::to_string(rank)+".csv");
        csv<<std::setprecision(17)<<"x,y,z,control,dual,riesz\n";
        for(const auto i:space.owned()){const auto &p=coordinates.at(i);csv<<p[0]<<","<<p[1]<<","<<(dim==3 ? p[dim-1] : 0)<<","<<input[i]<<","<<total[i]<<","<<riesz[i]<<"\n";}
        if(rank==0){std::ofstream out(this->get_output_directory()+"q1_checks.json");out<<std::setprecision(17)<<"{\"volume_error\":"<<volume_error<<",\"boundary_error\":"<<boundary_error<<",\"riesz_error\":"<<riesz_error<<",\"constant_mode_error\":"<<volume_identity<<",\"control_dofs\":"<<space.owned().size()<<"}\n";}
        return {"Independent Q1 density controls","volume + boundary pairing and consistent Riesz passed"};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(Check,"Q1 density control checks","Independent CG1 control-space sample and dual tests.")
}

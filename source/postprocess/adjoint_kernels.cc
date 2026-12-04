/*
  Copyright (C) 2011 - 2024 by the authors of the ASPECT code.

  This file is part of ASPECT.

  ASPECT is free software; you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation; either version 2, or (at your option)
  any later version.

  ASPECT is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with ASPECT; see the file LICENSE.  If not see
  <http://www.gnu.org/licenses/>.
*/

#include <aspect/adjoint/core/manager.h>
#include <aspect/adjoint/core/instantaneous_stokes_workflow.h>
#include <cctype>
#include <aspect/adjoint/core/kernel_calculator.h>
#include <aspect/postprocess/adjoint_kernels.h>

#include <aspect/adjoint/operators/conservative_cbf_controls.h>
#include <deal.II/dofs/dof_tools.h>

#include <fstream>
#include <iomanip>
#include <map>
#include <string>

namespace aspect
{
  namespace Postprocess
  {
    template <int dim>
    std::pair<std::string,std::string>
    AdjointKernels<dim>::execute(TableHandler &statistics)
    {
      const Adjoint::Manager<dim> &adjoint_manager = this->get_adjoint_manager();
      const Adjoint::KernelRepository<dim> &kernels = adjoint_manager.get_kernels();
      const std::map<std::string, double> objective_values =
        adjoint_manager.get_objective_values();

      statistics.add_value("Number of adjoint kernel contributions",
                           kernels.n_contributions());
      for (const auto &objective_value : objective_values)
        statistics.add_value("Adjoint objective " + objective_value.first,
                             objective_value.second);

      if (kernels.empty())
        return std::make_pair(std::string("Writing adjoint kernels"),
                              std::string("not available"));

      const unsigned int mpi_rank = Utilities::MPI::this_mpi_process(this->get_mpi_communicator());
      const std::string filename = this->get_output_directory()
                                   + "adjoint_kernels_rank_"
                                   + Utilities::int_to_string(mpi_rank, 5)
                                   + ".txt";

      std::ofstream out(filename);
      out << std::setprecision(16);
      out << "# time " << this->get_time() << "\n";
      out << "# timestep " << this->get_timestep_number() << "\n";
      for (const auto &objective_value : objective_values)
        out << "# objective_value\t" << objective_value.first << "\t" << objective_value.second << "\n";
      out << "# columns: objective term property active_cell_index cell_volume value\n";

      const Vector<double> &cell_volumes = kernels.cell_volumes();

      for (const auto &entry : kernels.contributions())
        {
          const Adjoint::KernelContributionKey &key = entry.first;
          const Vector<double> &values = entry.second;
          double local_integral = 0.0;

          // Kernel values are stored as cell averages. Multiplying by cell
          // volume gives the integral contribution of this objective, physics
          // term, and physical property.
          for (const auto &cell : this->get_triangulation().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                const unsigned int cell_index = cell->active_cell_index();
                local_integral += values(cell_index) * cell_volumes(cell_index);
              }

          const double integral = Utilities::MPI::sum(local_integral, this->get_mpi_communicator());
          out << "# contribution_integral\t"
              << key.objective_name << "\t"
              << key.physics_term_name << "\t"
              << Adjoint::property_name(key.property) << "\t"
              << integral << "\n";

          for (const auto &cell : this->get_triangulation().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                const unsigned int cell_index = cell->active_cell_index();
                out << key.objective_name << "\t"
                    << key.physics_term_name << "\t"
                    << Adjoint::property_name(key.property) << "\t"
                    << cell_index << "\t"
                    << cell_volumes(cell_index) << "\t"
                    << values(cell_index) << "\n";
              }

          out << "\n";
        }

      const auto native_names=adjoint_manager.get_native_conservative_objective_names();
      unsigned int native_index=0;
      for(const auto &name:native_names)
        {
          const auto &result=adjoint_manager.get_native_conservative_result(name);const auto &gradient=result.gradients;
          const auto &space=adjoint_manager.get_native_conservative_density_space();
          const auto points=DoFTools::map_dofs_to_support_points(this->get_mapping(),space.dof_handler());
          std::string label=name;for(auto &c:label)if(!std::isalnum(static_cast<unsigned char>(c)))c='_';
          const std::string prefix=this->get_output_directory()+"adjoint_native_"+Utilities::int_to_string(native_index++,3)+"_"+label;
          const std::string suffix="_rank_"+Utilities::int_to_string(mpi_rank,5)+".csv";
          std::ofstream density(prefix+"_q1_density"+suffix),viscosity(prefix+"_p0_viscosity"+suffix),diagnostics(prefix+"_diagnostics.txt");
          AssertThrow(density && viscosity && diagnostics,ExcMessage("Cannot write native conservative typed control results."));
          density<<std::setprecision(17)<<"global_control_dof";
          for(unsigned int d=0;d<dim;++d)density<<",x"<<d;
          density<<",coordinate_dual,l2_riesz\n";
          for(const auto i:space.owned())
            {density<<i;for(unsigned int d=0;d<dim;++d)density<<','<<points.at(i)[d];density<<','<<gradient.q1_density_dual[i]<<','<<gradient.q1_density_riesz[i]<<'\n';}
          viscosity<<std::setprecision(17)<<"cell_id,volume,additive_coordinate_dual,additive_l2_riesz,log_coordinate_dual,log_l2_riesz\n";
          for(const auto &cell:this->get_triangulation().active_cell_iterators())if(cell->is_locally_owned())
            {const auto e=cell->active_cell_index();const double volume=gradient.volumes[e];viscosity<<cell->id().to_string()<<','<<volume<<','<<gradient.additive_viscosity_dual[e]<<','<<gradient.additive_viscosity_dual[e]/volume<<','<<gradient.log_viscosity_dual[e]<<','<<gradient.log_viscosity_dual[e]/volume<<'\n';}
          diagnostics<<std::setprecision(17)<<"objective "<<name<<"\nvalue "<<objective_values.at(name)
                     <<"\nprimal_estimated "<<result.primal_estimated<<"\nprimal_tolerance "<<result.primal_tolerance
                     <<"\nprimal_before_true "<<result.primal_before_true<<"\nprimal_after_true "<<result.primal_after_true
                     <<"\ntranspose_augmented_true "<<result.transpose.augmented_true_residual<<"\ntranspose_raw_true "<<result.transpose.raw_true_residual
                     <<"\nrhs_compatibility_border_pairing "<<result.transpose.rhs_compatibility<<"\ngauge_multiplier "<<result.transpose.gauge_multiplier
                     <<"\nrepresentative_defect "<<result.representative_defect<<"\naccepted_snapshots "<<result.accepted_snapshots<<"\nnormalization_replay_error "<<result.normalization_replay_error<<'\n';
          statistics.add_value("Native adjoint "+name+" raw transpose residual",result.transpose.raw_true_residual);
          statistics.add_value("Native adjoint "+name+" post-normalization primal residual",result.primal_after_true);
        }

      if (native_names.empty() && objective_values.count("conservative CBF misfit") != 0)
        {
          const auto &gradient = adjoint_manager.get_conservative_cbf_gradients();
          const auto &space = adjoint_manager.get_conservative_cbf_density_space();
          const auto points = DoFTools::map_dofs_to_support_points(this->get_mapping(), space.dof_handler());
          const std::string suffix = Utilities::int_to_string(mpi_rank, 5) + ".csv";
          std::ofstream density(this->get_output_directory() + "adjoint_cbf_q1_density_rank_" + suffix);
          AssertThrow(density, ExcMessage("Cannot write the Q1 CBF density-control gradient."));
          density << std::setprecision(17) << "global_control_dof";
          for (unsigned int d = 0; d < dim; ++d)
            density << ",x" << d;
          density << ",coordinate_dual,l2_riesz\n";
          for (const auto i : space.owned())
            {
              density << i;
              for (unsigned int d = 0; d < dim; ++d)
                density << "," << points.at(i)[d];
              density << "," << gradient.q1_density_dual[i] << "," << gradient.q1_density_riesz[i] << "\n";
            }
          std::ofstream viscosity(this->get_output_directory() + "adjoint_cbf_p0_viscosity_rank_" + suffix);
          AssertThrow(viscosity, ExcMessage("Cannot write the P0 CBF viscosity-control gradient."));
          viscosity << std::setprecision(17)
                    << "cell_id,volume,additive_coordinate_dual,additive_l2_riesz,log_coordinate_dual,log_l2_riesz\n";
          for (const auto &cell : this->get_triangulation().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                const auto e = cell->active_cell_index();
                viscosity << cell->id().to_string() << "," << gradient.volumes[e]
                          << "," << gradient.additive_viscosity_dual[e]
                          << "," << gradient.additive_viscosity_dual[e]/gradient.volumes[e]
                          << "," << gradient.log_viscosity_dual[e]
                          << "," << gradient.log_viscosity_dual[e]/gradient.volumes[e] << "\n";
              }
        }

      return std::make_pair(std::string("Writing adjoint kernels"),
                            filename);
    }
  }
}

namespace aspect
{
  namespace Postprocess
  {
    ASPECT_REGISTER_POSTPROCESSOR(AdjointKernels,
                                  "adjoint kernels",
                                  "A postprocessor that writes adjoint kernel contributions assembled by the instantaneous Stokes adjoint workflow.")
  }
}

/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef _aspect_adjoint_operators_q1_density_control_h
#define _aspect_adjoint_operators_q1_density_control_h
#include <aspect/simulator_access.h>
#include <deal.II/fe/fe_q.h>
namespace aspect
{
  namespace Adjoint
  {
    /** Independent CG1 physical-density control on a fixed mesh. It owns its
     * DoFHandler, includes the constant and boundary modes, and inherits no
     * physical pressure gauge or temperature boundary constraints. All sample
     * covectors already contain their quadrature/observation weights.
     * Volume and boundary paths add to the same coordinate dual. */
    template<int dim> class Q1DensityControl : public SimulatorAccess<dim>
    {
      public:
        explicit Q1DensityControl(const Simulator<dim> &simulator);
        Q1DensityControl(const Q1DensityControl &)=delete;
        Q1DensityControl &operator=(const Q1DensityControl &)=delete;
        const DoFHandler<dim> &dof_handler() const;
        const IndexSet &owned() const;
        const IndexSet &relevant() const;
        LinearAlgebra::Vector vector() const;
        LinearAlgebra::Vector ghosted(const LinearAlgebra::Vector &values) const;
        std::vector<double> sample(const typename DoFHandler<dim>::active_cell_iterator &state_cell,
                                   const std::vector<Point<dim>> &physical_points,
                                   const LinearAlgebra::Vector &ghosted_control) const;
        void add_volume_samples(const typename DoFHandler<dim>::active_cell_iterator &state_cell,
                                const std::vector<Point<dim>> &physical_points,
                                const std::vector<double> &weighted_covectors,
                                LinearAlgebra::Vector &dual) const;
        void add_boundary_samples(const typename DoFHandler<dim>::active_cell_iterator &state_cell,
                                  const std::vector<Point<dim>> &physical_points,
                                  const std::vector<double> &weighted_covectors,
                                  LinearAlgebra::Vector &dual) const;
        /** Consistent L2 mass action and inverse; no lumped or volume-P0 map. */
        void mass_vmult(LinearAlgebra::Vector &dst,const LinearAlgebra::Vector &src) const;
        LinearAlgebra::Vector riesz(const LinearAlgebra::Vector &dual) const;
      private:
        void scatter(const typename DoFHandler<dim>::active_cell_iterator &state_cell,
                     const std::vector<Point<dim>> &physical_points,
                     const std::vector<double> &weighted_covectors,LinearAlgebra::Vector &dual) const;
        FE_Q<dim> element;
        DoFHandler<dim> controls;
        IndexSet relevant_indices;
    };
  }
}
#endif

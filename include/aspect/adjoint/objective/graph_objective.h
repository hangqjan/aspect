/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef _aspect_adjoint_graph_objective_h
#define _aspect_adjoint_graph_objective_h

#include <aspect/adjoint/objective/automatic_loss.h>
#include <aspect/adjoint/objective/objective_functional.h>
#include <aspect/adjoint/objective/observation_graph.h>
#include <aspect/adjoint/operators/dynamic_topography_boundary_operator.h>
#include <aspect/postprocess/dynamic_topography.h>
#include <aspect/postprocess/geoid_harmonics.h>
#include <fstream>
#include <iomanip>

namespace aspect::Adjoint::Objective
{
  using Harmonics = Postprocess::SphericalHarmonicCoefficients;

  template <>
  struct ObservationAdd<Harmonics>
  {
    static void apply(Harmonics &a, const Harmonics &b)
    {
      AssertThrow(a.minimum_degree()==b.minimum_degree() && a.maximum_degree()==b.maximum_degree(),
                  ExcMessage("Incompatible observation harmonic layouts."));
      for (unsigned int i=0; i<a.size(); ++i)
        {
          a.cosine(i) += b.cosine(i);
          a.sine(i) += b.sine(i);
        }
    }
  };

  /** Adapt one graph sweep to the three requests of the instantaneous manager.
   * Graphs are local to a call. Only direct kernels and the solve flag survive
   * RHS assembly, until collection or the next evaluation. */
  template <int dim>
  class GraphObjective : public Interface<dim>, public InstantaneousInterface<dim>
  {
    protected:
      struct Result
      {
        LinearAlgebra::BlockVector *rhs = nullptr;
        KernelRepository<dim> direct;
        bool needs_stokes = false;
      };
      using Graph = ObservationGraph<Result>;
      using Scalar = typename Graph::template Node<double>;
      using Spectrum = typename Graph::template Node<Harmonics>;

      virtual Scalar build(Graph &graph, bool evaluating) const = 0;

      /** Reusable terminal operation. Observations and weights are fixed. */
      static Scalar loss(Graph &graph, const Spectrum &prediction, const Harmonics &observed,
                         const std::vector<double> &weights, const double scale, const bool automatic)
      {
        return graph.map(prediction,
                         [&](const Harmonics &x)
        {
          double value = 0.;
          for (unsigned int i=0; i<x.size(); ++i)
            value += squared_loss(x.cosine(i),observed.cosine(i),scale,weights[i])
                     + squared_loss(x.sine(i),observed.sine(i),scale,weights[i]);
          return value;
        },
        [&observed,&weights,scale,automatic](const Harmonics &x, double, double seed)
        {
          auto q = x;
          for (unsigned int i=0; i<x.size(); ++i)
            {
              q.cosine(i) = seed*loss_seed(x.cosine(i),observed.cosine(i),scale,weights[i],automatic);
              q.sine(i) = seed*loss_seed(x.sine(i),observed.sine(i),scale,weights[i],automatic);
            }
          return q;
        });
      }

      /** Project once per boundary, using the same projected seed for both
       * state and material terms. Preserve the pressure normalization order. */
      template <typename Projection>
      void boundary(Result &out, const Postprocess::DynamicTopographyBoundary side,
                    const double exterior, Projection project) const
      {
        out.needs_stokes = true;
        const auto &indices = this->introspection().index_sets;
        LinearAlgebra::BlockVector dual(indices.system_partitioning,indices.system_relevant_partitioning,
                                        this->get_mpi_communicator());
        double area = 0., pressure = 0.;
        project(dual,area,pressure);
        const DynamicTopographyBoundaryOperator<dim> cbf(this->get_simulator());
        if (out.rhs)
          cbf.add_state_transpose(dual,area,pressure,exterior,*out.rhs,side);
        const auto &topography = this->get_postprocess_manager().template
                                 get_matching_active_plugin<Postprocess::DynamicTopography<dim>>();
        cbf.add_direct_kernel_contributions(dual,topography.topography_vector(),exterior,"",out.direct,side);
      }

      std::string rhs_prefix;
      mutable std::optional<Result> pending;

    public:
      double evaluate() const override
      {
        pending.reset();
        Graph graph;
        return build(graph,true).value();
      }

      void assemble_adjoint_right_hand_side(LinearAlgebra::BlockVector &rhs) const override
      {
        pending.reset();
        auto result = reverse(&rhs);
        if (!rhs_prefix.empty())
          {
            const auto rank = Utilities::MPI::this_mpi_process(this->get_mpi_communicator());
            std::ofstream out(this->get_output_directory()+rhs_prefix+Utilities::int_to_string(rank,5)+".txt");
            out << std::setprecision(17);
            const auto &blocks = this->introspection().block_indices;
            for (const auto block : {blocks.velocities,blocks.pressure})
              {
                const auto owned = rhs.block(block).locally_owned_elements();
                for (const auto index : owned)
                  out << block << ' ' << index << ' ' << rhs.block(block)[index] << '\n';
              }
            out.close();
            AssertThrow(out,ExcMessage("Failed writing observation RHS."));
          }
        pending.emplace(std::move(result));
      }

      bool requires_physical_stokes_adjoint() const override
      {
        return pending ? pending->needs_stokes : reverse(nullptr).needs_stokes;
      }

      void add_direct_kernel_contributions(const std::string &name, KernelRepository<dim> &kernels) const override
      {
        if (!pending)
          pending.emplace(reverse(nullptr));
        for (const auto &entry : pending->direct.contributions())
          kernels.add_contribution({name,entry.first.physics_term_name,entry.first.property},entry.second);
        for (const auto &entry : pending->direct.viscosity_control_gradients())
          kernels.add_viscosity_control_gradient(name,entry.first.second,entry.second);
        for (const auto &entry : pending->direct.density_control_covectors())
          kernels.add_density_control_covector(name,entry.second);
        pending.reset();
      }

    private:
      Result reverse(LinearAlgebra::BlockVector *rhs) const
      {
        Result result;
        result.rhs = rhs;
        Graph graph;
        const auto objective = build(graph,false);
        graph.reverse(objective,result);
        result.rhs = nullptr;
        return result;
      }
  };
}
#endif

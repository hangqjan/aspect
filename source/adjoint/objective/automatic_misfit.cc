/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#include <aspect/adjoint/objective/objective_functional.h>
#include <aspect/adjoint/objective/automatic_loss.h>
#include <aspect/material_model/interface.h>
#include <deal.II/base/parsed_function.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_values.h>

namespace aspect
{
  namespace Adjoint
  {
    /** Volume objective on physical Stokes fields. Only integrand() defines
     * the functional. Viscosity is independent here: the VP material pullback
     * subsequently completes both the state and direct control derivatives. */
    template<int dim>
    class AutomaticDifferentiatedObjective : public Objective::Interface<dim>,
      public Objective::NativeConservativeInterface<dim>
    {
      public:
        static void declare_parameters(ParameterHandler &prm)
        {
          prm.enter_subsection("Adjoint");
          prm.enter_subsection("Automatic misfit");
          prm.declare_entry("Quantity","velocity",Patterns::Selection("velocity|viscosity|stress"),
                            "Velocity, scalar viscosity, or Cauchy traction on a plane with normal e_x.");
          prm.declare_entry("Weight","1",Patterns::Double(0),"Volume weight.");
          prm.declare_entry("Scale","1",Patterns::Double(0),"Positive residual scale in SI units.");
          prm.enter_subsection("Target");
          Functions::ParsedFunction<dim>::declare_parameters(prm,dim);
          prm.leave_subsection();
          prm.leave_subsection();
          prm.leave_subsection();
        }

        void parse_parameters(ParameterHandler &prm) override
        {
          Objective::require_sacado();
          prm.enter_subsection("Adjoint");
          prm.enter_subsection("Automatic misfit");
          quantity=prm.get("Quantity");
          weight=prm.get_double("Weight");
          scale=prm.get_double("Scale");
          AssertThrow(scale>0 && std::isfinite(scale) && std::isfinite(weight),
                      ExcMessage("Expected a finite weight and a finite positive scale."));
          prm.enter_subsection("Target");
          target.parse_parameters(prm);
          prm.leave_subsection();
          prm.leave_subsection();
          prm.leave_subsection();
        }

        double evaluate() const override
        {
          return integrate(nullptr);
        }

        Objective::NativeConservativeSeed<dim> native_conservative_seed() const override
        {
          Objective::NativeConservativeSeed<dim> seed;
          integrate(&seed);
          return seed;
        }

      private:
        std::string quantity;
        double weight=1,scale=1;
        Functions::ParsedFunction<dim> target{dim};

        template<typename Number>
        Number integrand(const Point<dim> &x, const Tensor<1,dim,Number> &u,
                         const SymmetricTensor<2,dim,Number> &strain,
                         const Number &p, const Number &eta) const
        {
          if (quantity=="viscosity")
            return Objective::squared_loss(eta,target.value(x,0),scale,weight);

          Number value=0.;
          for (unsigned int i=0;i<dim;++i)
            {
              Number prediction=u[i];
              if (quantity=="stress")
                {
                  prediction=2.*eta*strain[i][0];
                  if (i==0)
                    prediction-=p+(2./3.)*eta*trace(strain);
                }
              value+=Objective::squared_loss(prediction,target.value(x,i),scale,weight);
            }
          return value;
        }

        double integrate(Objective::NativeConservativeSeed<dim> *seed) const
        {
          const auto &intro=this->introspection();
          const auto &fe=this->get_fe();
          const auto comm=this->get_mpi_communicator();
          FEValues<dim> volume(this->get_mapping(),fe,QGauss<dim>(3),
                               update_values|update_gradients|update_quadrature_points|update_JxW_values);
          const unsigned int nq=volume.n_quadrature_points;
          if (seed)
            {
              seed->physical_state.reinit(intro.index_sets.system_partitioning,comm);
              seed->physical_state=0.;
              seed->direct_paths.emplace_back();
            }
          double value=0.;
          for (const auto &cell:this->get_dof_handler().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                volume.reinit(cell);
                MaterialModel::MaterialModelInputs<dim> in(volume,cell,intro,this->get_solution());
                in.requested_properties=MaterialModel::MaterialProperties::viscosity|MaterialModel::MaterialProperties::density;
                MaterialModel::MaterialModelOutputs<dim> out(nq,this->n_compositional_fields());
                this->get_material_model().evaluate(in,out);
                Vector<double> local(fe.dofs_per_cell);
                CBFMaterialCovectors<dim> sample;
                if (seed)
                  {
                    sample.cell=cell;
                    sample.volume_points=volume.get_quadrature_points();
                    sample.viscosity.resize(nq);
                  }
                for (unsigned int q=0;q<nq;++q)
                  {
                    const double w=volume.JxW(q);
                    if (!seed)
                      {
                        value+=w*integrand(in.position[q],in.velocity[q],in.strain_rate[q],in.pressure[q],out.viscosities[q]);
                        continue;
                      }
#ifdef DEAL_II_TRILINOS_WITH_SACADO
                    constexpr int n=SymmetricTensor<2,dim>::n_independent_components;
                    constexpr int width=dim+n+2;
                    using Active=Sacado::Fad::SFad<double,width>;
                    Tensor<1,dim,Active> u;
                    SymmetricTensor<2,dim,Active> strain;
                    for (int i=0;i<dim;++i)
                      u[i]=Active(width,i,in.velocity[q][i]);
                    for (int k=0;k<n;++k)
                      strain.access_raw_entry(k)=Active(width,dim+k,in.strain_rate[q].access_raw_entry(k));
                    const Active loss=integrand(in.position[q],u,strain,Active(width,width-2,in.pressure[q]),
                                                Active(width,width-1,out.viscosities[q]));
                    sample.viscosity[q]=w*loss.dx(width-1);
                    for (unsigned int i=0;i<fe.dofs_per_cell;++i)
                      {
                        const auto phi=volume[intro.extractors.velocities].value(i,q);
                        const auto eps=volume[intro.extractors.velocities].symmetric_gradient(i,q);
                        double dual=loss.dx(width-2)*volume[intro.extractors.pressure].value(i,q);
                        for (int j=0;j<dim;++j)
                          dual+=loss.dx(j)*phi[j];
                        // Each independent shear component is seeded once.
                        for (int k=0;k<n;++k)
                          dual+=loss.dx(dim+k)*eps.access_raw_entry(k);
                        local[i]+=w*dual;
                      }
#endif
                  }
                if (seed)
                  {
                    cell->distribute_local_to_global(local,seed->physical_state);
                    seed->direct_paths.front().material.push_back(std::move(sample));
                  }
              }
          if (seed)
            seed->physical_state.compress(VectorOperation::add);
          return Utilities::MPI::sum(value,comm);
        }
    };

    ASPECT_REGISTER_ADJOINT_OBJECTIVE(AutomaticDifferentiatedObjective,"automatic misfit",
                                      "Sacado volume objective for conservative Visco Plastic controls. "
                                      "Target has dim components. Viscosity uses the first component.")
  }
}

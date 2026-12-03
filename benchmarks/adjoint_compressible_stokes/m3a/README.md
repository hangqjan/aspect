# M3a: conservative instantaneous velocity objectives and independent controls

This stage follows the accepted [native forward/MMS](../conservative_acceptance/README.md)
and [distributed transpose](../m2b/README.md) stages. The default normalized
forward discretization and the legacy incompressible adjoint remain unchanged.

## User selection and admission

Select `Formulation / Reference density discretization = conservative weak form`
with `Mass conservation = implicit reference density profile`, then
`Nonlinear solver scheme = no Advection, adjoint Stokes` and
`Adjoint / List of objectives = velocity misfit`. These parameters select a
spatial weak discretization and an instantaneous reverse workflow, not an
explicit time or Picard treatment. See [base.prm](base.prm) for a complete
nondimensional fixture; its material plugin is test-only.

`Adjoint / Velocity misfit / Functional` selects `squared misfit` (default) or
`linear` (a separate sign diagnostic); `Weight` is a constant nonnegative
weight. `Target velocity / Function expression` has dim Cartesian components
in physical velocity units. Targets are fixed during the instantaneous solve.

Admission is deliberately narrow: frozen pressure/strain-independent viscosity
and buoyancy density, native prescribed Function reference density, fixed mesh,
nonperiodic uniformly refined Q2/Q1 box, homogeneous closed impermeable
boundaries, surface or volume pressure normalization, assembled block AMG,
no averaging/additional RHS/dilation/elasticity/melt. Other objective types,
nonlinear iterations, time evolution, adaptive/hanging/periodic configurations,
and other gauges remain outside this acceptance.

## Reverse graph and signs

For J = w/2 integral |u-u_obs|^2, assemble the positive derivative
j_u = E^T integral w (u-u_obs).phi_u, j_p=0. For the linear diagnostic,
J = w integral u_obs.u and j_u uses w u_obs instead. The objective and its
seed use the same velocity quadrature; no pressure or direct material seed is
introduced.

With the actual scaled free residual R=K x-b and the actual condensed pressure
mean F, solve

```
[ K^T  F ] [psi] = [j]
[ Z^T  0 ] [ nu]   [0]
```

using M2b. psi is an algebraic residual cotangent. The reduced material
coordinate dual is **-psi^T R_m**. This convention is confined to the new
conservative branch; the legacy incompressible kernel implementation is not
reinterpreted or changed. Velocity seeds are gauge invariant, so nu should be
near zero; raw pressure seed behavior belongs to the earlier M2b tests.

Before building any objective or adjoint, a scoped solver observer captures the
actual forward SolverControl tolerance and estimate. After normalization the
workflow independently evaluates K x-b, with physical pressure divided by s_p
and constrained dummy entries zeroed. It refuses to proceed unless this true
residual meets the actual tolerance (with the stated 1.05 comparison margin).
Neither K, b, pressure, nor the residual is modified to obtain acceptance.

## Explicit physical control spaces

`ConservativeStokesControls::evaluate(psi)` returns owned-cell coordinate
duals for three independent P0 physical controls:

| Control | Perturbation at quadrature points | Coordinate dual |
|---|---|---|
| additive viscosity | eta <- eta + m_e | -sum_q bar_eta(q) |
| log viscosity | eta <- eta exp(m_e) | -sum_q eta(q) bar_eta(q) |
| buoyancy density | rho_b <- rho_b + m_e | -sum_q bar_rho_b(q) |

The exact-type coefficient registry supplies bar_eta and bar_rho_b, including
the actual compressible 1/3 strain correction when that assembler is active.
JxW occurs exactly once in these covectors. Log viscosity is differentiated
before integration; multiplying an additive cell average by average viscosity
would generally be wrong. The P0 mass matrix is diag(volume_e), hence the L2
Riesz representation is coordinate_dual_e/volume_e and the pairing is
sum_e volume_e Riesz_e delta_m_e. Only locally owned active-cell entries are
populated; exported CSV rows use CellId to identify them across MPI partitions.
FE evaluation uses a short-lived ghosted adjoint view; reductions use owned data.

The production KernelRepository exports the two additive physical-property
Riesz fields under `conservative Stokes independent P0 controls`. The typed
control API additionally exposes log viscosity. This stage does not make the
old optimizer or a material-input chain infer log/additive control semantics.
All three physical controls hold rho0 fixed; the prescribed Function reference
profile prevents an unaccounted constitutive reference-profile chain.
Reference-density parameter inversion is separate work. Its conservative
sample VJP has already been tested as s_p grad(psi_p).u JxW; the normalized
ratio/depth derivative formula is never reused.

Natural pressure scaling is recomputed in every perturbed forward solve.
Its coordinate derivative contributes terms proportional to accepted residuals
and a gauge multiplier; for this gauge-invariant velocity objective these
vanish in the exact solve. Fixed scaling 0.1/2.3/10 and natural scaling are
therefore compared using actual reduced derivatives. This does not open
pressure objectives, where physical seed and gauge maps need additional care.

## Reproduction and evidence

Build the executable and matching plugin using `ASPECT_SETUP_PLUGIN`; use six
compiler jobs on the current machine. Then run:

```
python3 benchmarks/adjoint_compressible_stokes/m3a/run_checks.py --build debug
python3 benchmarks/adjoint_compressible_stokes/m3a/run_checks.py --build release
python3 benchmarks/adjoint_compressible_stokes/m3a/run_rejections.py --build debug
python3 benchmarks/adjoint_compressible_stokes/m3a/run_rejections.py --build release
```

The runner rebuilds material coefficients/matrix for each signed perturbation;
no manufactured extra body-force term is added. It checks central differences,
Taylor remainders for several step sizes, P0 dual/Riesz pairing, the production
repository against the typed API, natural/fixed scaling, serial/MPI-2,
surface/volume gauges, constant/variable reference density, nonzero velocity
targets, individual boundary/interior cells, mixed/random directions and a
3D coefficient field with genuine transverse variation. `--quick` is separate
from full acceptance and writes a separate quick summary.

The earlier user-requested quota pause is preserved in
`paused_validation_2026-12-03`; it is historical partial evidence, not full
acceptance. Final results and source provenance belong in `validation/`.

The final benchmark explicitly sets zero cheap Stokes steps, selecting the
existing expensive preconditioner at relative tolerance 1e-12. This is a
fixture solver setting, not a changed ASPECT default. The ordinary cheap-solver
and tighter-tolerance failures are retained in
[the residual admission experiment](initial_tolerance_rejections/README.md).
At least one uniform refinement and exact native Box/Function types are required;
the potentially multi-null single-cell case is rejected before the solve.

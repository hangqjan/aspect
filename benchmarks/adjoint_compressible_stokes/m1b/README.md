# M1b Local Stokes coefficient VJPs

This gate adds coefficient pullbacks paired with actual forward assembler types.
The current production adjoint workflow remains behind its existing
incompressibility checks. No new state-adjoint solver or reduced gradient is
claimed by this gate.

## Residual and sampling contract

The API computes `ell^T R_y` for `R = Kx - b`, at fixed FE state, geometry,
gravity and pressure scaling. It adds quadrature-weighted output covectors;
there is no objective sign, cell-volume normalization or FE/Riesz projection.
For a positive-seed adjoint `R_x^T psi = J_x`, the driver subtracts this residual
pullback and adds direct objective derivatives separately.

The standard registry pairs three exact dynamic types:

| Forward contribution | Material-output VJP | Reference-sample VJP |
| --- | --- | --- |
| `StokesIncompressibleTerms` | `bar_eta += 2 eps(u):eps(ell_u) JxW`; `bar_rho += -g.ell_u JxW` | Independent |
| `StokesCompressibleStrainRateViscosityTerm` | `bar_eta += -2/3 div(u) div(ell_u) JxW` | Independent |
| `StokesImplicitReferenceDensityCompressibilityTerm` | Independent | `bar_rho0 += s_p ell_p (g_hat.u) rho0_z/rho0^2 JxW`; `bar_rho0_z += -s_p ell_p (g_hat.u)/rho0 JxW` |

`ell_p` is the algebraic pressure-row FE function before multiplication by
`s_p`. `rho` in material outputs is buoyancy-producing material density;
`rho0` and `rho0_z` are separate samples returned by the reference-state model.
Their cotangents do not yet differentiate the reference-profile plugin or its
numerical depth-derivative stencil.

`add_log_viscosity_pullback` applies `bar_m(q) += eta(q) bar_eta(q)` pointwise,
for `m=log(eta/eta_ref)`, before projection. It does not multiply by JxW again.
The material-output seed type is shared with the existing
`MaterialModelAdjoint`, allowing its material-input chain rule to be applied by
a later driver. The new class itself does not execute that material chain.

## Binding and failure behavior

Factories receive the actual forward assembler instance and are keyed by exact
dynamic type. Inheriting from a known class does not opt a plugin into a VJP.
The binding follows the active cell list, records compatibility as a global
operation and excludes numerical preconditioners. The compatibility projection
is not differentiated by these cell adapters.

Unknown physical terms, duplicate residual types/IDs, boundary terms, incomplete
capabilities and unsupported base options are rejected. Current options must be
supplied again at evaluation. Reset, list movement, instance changes and an
exact-type change even at a reused address invalidate the binding. All standard
adapters are stateless. A caller changing plugin configuration must reset and
rebind; this interface does not fingerprint arbitrary plugin-private state.

Every call checks sample/seed sizes and finite values, positive JxW, positive
pressure scaling, and (where used) positive reference density and nonzero
gravity. Averaged samples are rejected pending an averaging transpose. Adapter
increments are private until validation completes; exceptions, invalid shapes
and non-finite results leave caller outputs unchanged. Existing material and
reference seeds accumulate, including preservation of unrelated material seeds.

The immutable context is a call-scoped view of caller-owned quadrature data.
No Simulator, material, mesh or FE cache is owned; no MPI collective runs in a
cell adapter. The caller must supply the actual coefficient linearization and
sampling policy used by forward assembly. Current-state Jacobians, constraints,
gauge, global maps, material-input scattering and historical dependencies are
separate implementation gates.

## Unit verification

Run in each ASPECT build directory:

```sh
./aspect --test '[stokes-coefficient-vjp]'
mpiexec -n 2 ./aspect --test '[stokes-coefficient-vjp]'
```

The independent oracle assembles dense local Q2/Q1 matrices and RHSs on non-unit
2D/3D cells, using explicit three-dimensional stress components. It never calls
the candidate VJP/helper to construct its residual. It checks each physical term
and combinations, scaling 0.2/1/7, six coefficient/control directions and three
FD steps. Further tests cover pressure-only cotangents, additive accumulation,
log controls, plugin opt-in and failure/rollback paths.

## Actual forward assembler verification

Build the fixture against the matching ASPECT build:

```sh
cmake -S /path/to/aspect/benchmarks/adjoint_compressible_stokes/m1b \
  -B /path/to/m1b-plugin -D Aspect_DIR=/path/to/aspect-build \
  -D CMAKE_BUILD_TYPE=Release
cmake --build /path/to/m1b-plugin -j 6
python3 /path/to/aspect/benchmarks/adjoint_compressible_stokes/m1b/run_forward_check.py \
  --aspect /path/to/aspect-build/aspect \
  --plugin /path/to/m1b-plugin/libadjoint_stokes_coefficient_vjp.release.so \
  --workdir /path/to/new-results --ranks 1
```

Repeat with `--ranks 2` and a new output directory; use the corresponding Debug
plugin for the Debug build. The driver never deletes existing outputs.

The plugin reads the actual post-signal assembler list and calls the initialized
forward objects on detached Scratch/CopyData. All tests use non-unit pressure
scaling 2.3. They compare finite differences of the actual local `ell^T(Kx-b)`
to the new coefficient pullback, using nonzero-divergence synthetic FE states.
The global hydrostatic model initializes the machinery; its zero-flow solution
is not used to establish a nontrivial derivative. Both incompressible and
compressible/implicit-reference configurations are tested. Global compatibility
helpers and preconditioners are excluded from this local residual audit.

Validation details, reproducible commands, source fingerprints and results are
in `VALIDATION_2026-12-02.md` and `validation/`.

Optional per-perturbation CSV export (the directory must exist and filenames
must be new):

```sh
mkdir /path/to/new-fd-records
ASPECT_M1B_FD_CSV_DIR=/path/to/new-fd-records ./aspect --test '[stokes-coefficient-vjp]'
```

For MPI each rank writes distinct files. `plot_local_fd.py --debug <csv-dir>
--release <csv-dir> --output <new-png>` reproduces the archived local error plot.

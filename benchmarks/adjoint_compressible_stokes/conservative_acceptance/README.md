# Conservative reference-density acceptance

The new **spatial** option is selected explicitly:

```text
subsection Formulation
  set Formulation = custom
  set Mass conservation = implicit reference density profile
  set Reference density discretization = conservative weak form
  set Temperature equation = reference density profile
end
```

`Reference density discretization` defaults to `normalized`. The new choice
does not select explicit time stepping or lagged Picard treatment. The initial
envelope is an instantaneous (`End time = Start time`), fixed-mesh, frozen
pressure/strain-independent coefficient calculation with assembled block AMG,
continuous mixed pressure, no averaging and homogeneous closed impermeable
boundaries. Unsupported configurations fail before assembly. Existing
compressible production adjoint admission remains closed until M2b/M3a.

ASPECT's existing `Use locally conservative discretization` option selects
discontinuous pressure; it is a separate choice and is not supported together
with this initial conservative-reference mode.

Run from the ASPECT repository root:

```sh
cmake -S benchmarks/adjoint_compressible_stokes/conservative_acceptance \
  -B /tmp/aspect-conservative-acceptance/plugin-release \
  -DAspect_DIR="$PWD/build-adjoint-release" -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/aspect-conservative-acceptance/plugin-release -j 6
python3 benchmarks/adjoint_compressible_stokes/conservative_acceptance/run_acceptance.py --build release
```

For Debug use `plugin-debug`, `build-no-unity`, `Debug` and `--build debug`.
NumPy/SciPy and MPI are required. The driver limits BLAS threads for the small
dense oracles; core compilation uses `-j 6`. `--quick` runs six controls. The
complete suite has 42 actual solves per build and preserves expected failures
of the **true-residual acceptance criterion** for some original normalized
states, even when their processes return success.

The plugin never replaces a forward assembler. It selects the actual parameter
and records actual native matrices, pre/post-normalization states, solver
controls, local coefficient-VJP checks, conservative pressure moments and
small serial C++ gauged-transpose diagnostics. Python independently constructs
the transpose, SVD nullspaces and bordered reference. Manufactured errors use
independent higher-order quadrature.

The exact manufactured mass flux is
`rho0*u = (a(x)*b'(z), -a'(x)*b(z))`, with
`a=x^2(1-x)^2`, `b=z^2(1-z)^2`, `rho0=exp(beta*(1-z))`.
Horizontal momentum determines pressure by integrating the divergence of
the compressible stress from `x=1/2`; add `10*(1-z)` to obtain positive
buoyancy density. Vertical momentum then defines that density. Surface mean
pressure is zero by symmetry. Both formulations use this same continuum
solution and unmodified body force. Its reflection symmetry deliberately
provides a compatible nonzero-flow family for the normalized convergence
study; separate asymmetric controls retain the original incompatibility.
The 3D solution is extruded in y with impermeable free-slip front/back faces.

`generate_manufactured.py` (SymPy) checks the symbolic mass-flux and horizontal
momentum identities and regenerates `manufactured.h`; format that generated
header with the repository's AStyle settings after regeneration.

The manufactured family changes its forcing with beta to preserve the exact
continuum solution. It is not used as a global beta-gradient test. Global
reference-parameter finite differences use the separate frozen-buoyancy
fixture; local native VJP checks hold the material outputs and state fixed.

All raw case data are archived under `validation/cases/`, with matrix JSON
compressed as gzip. Full summaries, hashes, rejection logs and convergence
figures accompany the decision and validation records. Temporary runtime
outputs can be reconstructed from the archived inputs and this driver.

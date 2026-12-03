# M2a: assembled Stokes transpose and independent algebraic oracle

This diagnostic uses the actual initialized forward assemblers. It assembles
without running a Stokes solver, so an incompatible physical RHS can be measured
without first requiring a converged forward solution. It does not enable
compressible production adjoints or provide a distributed transpose inverse.

Build the plugin against the matching ASPECT build:

```sh
cmake -S benchmarks/adjoint_compressible_stokes/m2a \
  -B /tmp/aspect-compressibility-m2a/plugin-debug \
  -DAspect_DIR="$PWD/build-no-unity" -DCMAKE_BUILD_TYPE=Debug
cmake --build /tmp/aspect-compressibility-m2a/plugin-debug -j 6
python3 benchmarks/adjoint_compressible_stokes/m2a/run_oracle.py --build debug
```

For Release, use `plugin-release`, `build-adjoint-release`, `Release` and
`--build release`. NumPy and SciPy are required. The driver invokes MPI when a
case requests two ranks. `--quick` runs only the smallest 2D serial controls.
Use a distinct `--output` directory for an independent rerun; plugin directories
must be placed below that directory too. Dense matrices and per-case ASPECT
output are deliberately stored outside the repository.

The exporter supplies:

- The stored two-block matrix, actual RHS, and closed homogeneous constraints.
- A separate cell-wise reassembly of raw matrix/RHS by the same forward objects.
- Mixed, velocity-only and pressure-only multiplication, transpose, additive
  multiplication and residual probes of the shared `internal::StokesBlock`.
- The actual primal RHS compatibility map applied to a nonzero synthetic RHS.
- Actual pressure normalization applied to a physical pressure vector and zero,
  together with independently integrated surface/volume gauge functionals.
- DoF component/support-point keys to compare different MPI numberings.

The Python oracle constructs `Kf = E.T @ Kraw @ E` independently and compares it
to the stored free principal block. Constraint dummy rows never enter the SVD,
nullspace or inverse. Dense `Kf.T` is the transpose oracle; no candidate transpose
action constructs the reference. SVD supplies distinct left/right nullspaces.
The bordered system `[[Kf,L],[F.T,0]]` tests compatible solves, an intentionally
incompatible RHS, gauge-invariant transpose seeds, inverse duality and gauge
changes. Pressure row and pressure unknown scaling are both undone when
comparing physical matrices across scaling factors and MPI partitions.

Diagnostic correctness and real-RHS compatibility are separate results in the
summary JSON. A nonzero real-RHS left-null defect is a production gate failure,
even when the augmented residual is small. Its multiplier is reported explicitly;
the benchmark never labels a silently projected forcing as the original solve.
The summary also reports the defect after undoing pressure row/unknown scaling;
this physical-coordinate measure allows comparison between scaling factors.

Scope: fixed box meshes (including initial hanging-node refinement), continuous
Q2/Q1, homogeneous no-slip constraints,
frozen spatial coefficients, no material averaging, assembled Picard/AMG path.
Dense exports are capped at 1000 Stokes DoFs. Test-only environment variables
`M2A_LOAD`, `M2A_SCALING` and `M2A_COMPRESSIBLE` select the fixture. The custom
material has positive variable viscosity and optional nonhydrostatic buoyancy.
Its compressible flag selects the actual forward stress correction separately
from the implicit reference-profile term. Debug stack-trace expansion is
suppressed in this test plugin to avoid a macOS symbolizer issue; failed
assertions and diagnostics still fail the run.

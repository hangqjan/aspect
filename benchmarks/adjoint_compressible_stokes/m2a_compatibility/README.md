# M2a compatibility follow-up

This benchmark audits actual forward solves of the original normalized
continuity operator and an **experimental conservative weak operator**.
It does not change production defaults or enable compressible adjoints.

The probe loads the M2a plugin for its frozen material fixture and a second
plugin for solver snapshots and the optional test assembler. Build both against
the matching ASPECT binary. Run from the repository root:

```sh
cmake -S benchmarks/adjoint_compressible_stokes/m2a \
  -B /tmp/aspect-compressibility-m2a/plugin-debug \
  -DAspect_DIR="$PWD/build-no-unity" -DCMAKE_BUILD_TYPE=Debug
cmake --build /tmp/aspect-compressibility-m2a/plugin-debug -j 6
cmake -S benchmarks/adjoint_compressible_stokes/m2a_compatibility \
  -B /tmp/aspect-compressibility-m2c/plugin-debug \
  -DAspect_DIR="$PWD/build-no-unity" -DCMAKE_BUILD_TYPE=Debug
cmake --build /tmp/aspect-compressibility-m2c/plugin-debug -j 6
python3 benchmarks/adjoint_compressible_stokes/m2a_compatibility/run_probe.py --build debug
```

For Release, replace `plugin-debug`, `build-no-unity`, `Debug`, and `--build debug`
with `plugin-release`, `build-adjoint-release`, `Release`, and `--build release`.
NumPy/SciPy are required. MPI must be available. `--quick` runs four small controls.
The full driver runs 29 cases per build; the final summary distinguishes a
successful process exit from a genuinely acceptable final residual.

`assembled_system.json` captures the actual matrix/RHS and, after a reported
successful solve, the physical state **before** pressure normalization.
`final_system.json` captures the final postprocessed state. Neither path invokes
the assembly-only diagnostic or changes the actual solver's matrix/RHS.
`solver_controls.json` preserves both FGMRES histories and their actual absolute
tolerance. Constraint dummy rows are excluded from the dense diagnostic.

The test assembler is activated only by `M2C_CONTINUITY=conservative` in the
explicitly loaded plugin. It replaces the implicit reference contribution and
cancels the base divergence block, yielding
`D_ij = s_p int rho0 grad(q_i).phi_j`. The momentum matrix and load are unchanged.
This changes the finite-dimensional forward problem. The prototype is not a
production mass-conservation option or registered coefficient-VJP adapter.

All fixtures use homogeneous no-slip box boundaries, continuous Q2/Q1, a fixed
mesh and frozen spatial coefficients. Conservative beta/reference-density and
buoyancy-load direction checks use an independently exported analytic direction,
a dense bordered transpose, and finite differences of actual forward solves.
They do not certify a production reduced-gradient workflow.

Dense outputs remain under `/tmp/aspect-compressibility-m2c/`. Selected complete
snapshots, inputs, logs, summaries and source fingerprints are archived in
`validation/`. Temporary directories may be removed by the operating system;
the commands above rebuild them. To regenerate the evidence figure:

```sh
python3 benchmarks/adjoint_compressible_stokes/m2a_compatibility/plot_evidence.py \
  benchmarks/adjoint_compressible_stokes/m2a_compatibility/validation/summary-debug.json \
  /tmp/aspect-compressibility-evidence.png
```

Read `FINDINGS_2026-12-03.md` before selecting a production formulation.

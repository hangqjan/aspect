# M3b conservative CBF with continuous Q1 density

This acceptance covers the user's selected continuous Q1 density control,
including the **total material density** trace used by the native CBF denominator.
It supersedes the pending choice in the initial fixed-state audit, whose data
and P0 ambiguity findings remain preserved. The historical client 80G incident
is separately documented in [the memory investigation](memory/INVESTIGATION_2026-12-03.md);
its root cause is not resolved by these numerical tests.

## Architecture and signs

The opt-in objective is `conservative CBF misfit`. Surface/CMB weights and target
functions are parameters; the density control parameter is `continuous Q1`.
M3a's velocity objective and P0 material controls retain their original semantics.

`Q1DensityControl` owns a separate FE_Q(1) DoFHandler. Volume quadrature and
boundary support-point sampling/scatter are distinct operations into the same
coordinate dual. A consistent mass solve provides the L2 Riesz representative.
Physical temperature boundary constraints do not constrain this density space.

`ConservativeCBF` reverses native dynamic topography, including the compressible
strain correction in both velocity and direct viscosity, pressure mean
subtraction, volume density, signed boundary density contrast and shared-node
mass inversion. It returns physical state and material covectors, independently
of a particular control space or target.

Sparse owner exchange checks the minimum/maximum actual total density at each
shared support node. Inconsistent traces are refused collectively. One
representative writes the reverse nodal contribution; volume/support scatter
then accumulates in Q1. Serial/MPI and coordinatewise checks validate the composed
operation; continuity alone is not used as a correctness argument.

The objective applies the exact FE constraint transpose and physical-to-solver
pressure scaling once, checks the unprojected constant-pressure pairing, and
uses the positive objective seed in the actual conservative transpose solve.
Implicit material gradients are **negative residual VJP** plus the direct CBF
paths. No RHS projection or residual correction was added.

`adjoint kernels` exports Q1 coordinate dual/Riesz and P0 additive/log viscosity
dual/Riesz in separate CSV files. The P0 kernel repository contains viscosity;
nodal density is not disguised as a cellwise field.

## Numerical acceptance matrix

All counts below are **per build**, Debug and Release, on the same frozen
instantaneous conservative forward baseline.

| Check | Count / result |
|---|---|
| Independent Q1 space checks | 9 cases; 2D/3D, MPI 1/2/3, volume/support pairing, constant mode, consistent Riesz |
| Independent native CBF fixed-state audit | 81 cases; 72 smooth paths plus 9 historical P0 trace diagnostics |
| Combined fixed-state material FD | 30 cases × 5 isolated paths: eta, log eta, total rho, volume rho, support rho |
| Denominator omission | 21 active mutations rejected; 9 interior directions have zero direct denominator sensitivity |
| Stress-correction omission | All 9 velocity and 9 direct-viscosity mutations rejected, including 3D |
| Complete reduced objective | 241 actual forward/transpose solves, 54 derivative groups |
| Reduced Taylor orders | Debug 1.981076–2.051781; Release 1.981076–2.051782 |
| Additional 3D partition/scaling/gauge | 6 cases; scalar and coordinatewise Q1/P0 comparisons |
| Unsupported/input refusals | 8, including P0/DG density and discontinuous total background at MPI 1/2 |
| Native CSV exporter | MPI 3: 25 unique Q1 nodes, 16 P0 cells, gradients match independent reads |
| Preserved M3a regression | 157 actual solves and 39 derivative groups; original fixtures unchanged |
| Preserved M3a refusals | 7, with original fixtures and expected diagnostics unchanged |
| Existing adjoint/initial-temperature/geoid unit filter | 1287 assertions / 24 cases |
| Conservative unit checks | 70 serial assertions; 40 per MPI rank with MPI 2 |

Reduced cases include surface, CMB and mixed targets, nonzero observations,
spatially varying continuous total density, nonzero divergence, safe nonzero
density contrasts, boundary/interior/random directions, free-slip impermeable
faces, reversed gravity, pressure scales 0.1/2.3/10/natural and surface/volume
gauges. CSV comparisons use physical coordinates or CellId across partitions.

Every reduced solve retains estimated **and independently evaluated true**
primal/transpose residuals. The largest true/tolerance ratios are 0.999163 for
the primal and 0.922887 for the transpose. No success is inferred solely from
the solver's estimated residual. Per-case values are in `q1_validation/`.
The normalized/conservative residual-floor and manufactured-solution comparisons
remain in the earlier conservative acceptance packet; this stage does not
replace, project or reinterpret those normalized incompatibility results.

The initial coarse central-difference threshold experiment is preserved in
`reduced/coarse_step_experiment/`. Its O(h²) truncation exceeded a threshold for
a nearly cancelled boundary-viscosity direction. The final protocol checks
accuracy at the finest h and independently checks Taylor orders at all h;
no gradient or solver formula was changed to obtain this result.

## Scope and reproducibility

Supported here: frozen coefficients, fixed uniform nonperiodic Box mesh,
validated Q2 velocity/temperature and Q1 pressure, at least one refinement,
closed impermeable boundary, surface/volume gauge and exact supported assembler
and reference-density types. Hanging constraints are explicitly refused.
P0/DG density with this CBF denominator is unsupported; P0 viscosity remains
supported. Time dependence, nonlinear differentiation, other geometries/BCs,
AMR/hanging constraints and explicit-compressibility implicitization are not
accepted by this packet. A future boundary trace/projection operator is a
separate extension.

`archive_q1.py` requires complete successful suites and source-preservation
hashes before writing `q1_validation/metadata.json`. The packet contains native
inputs, compressed solver logs, coordinate gradients, scalar FD/Taylor results,
refusals, mutations, memory evidence and source/binary hashes. Original M3a
and initial M3b evidence are retained as historical source epochs.

M3b closes only with the complete generated packet. M3c has not started.

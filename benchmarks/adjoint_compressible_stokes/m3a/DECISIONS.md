# M3a decisions — 2026-12-03

1. Open a distinct conservative velocity-only workflow after native forward/MMS
   and distributed M2b acceptance. Reject normalized+new positive-seed objective
   rather than route it through the old symmetric/sign convention.
2. Use positive J_x and -psi^T R_m consistently. Keep old incompressible code
   and regression sources unchanged. A linear velocity functional is tested
   separately to expose sign mistakes independently of squared misfit terms.
3. Reject an inaccurate normalized physical forward state at the reverse entry.
   Compare an independently recomputed actual residual with the actual solver
   tolerance; a successful solver status alone is insufficient. Preserve the
   known normalized incompatibility, pressure drift and roundoff datasets.
4. Use explicit independent physical P0 controls, with coordinate duals and
   diagonal L2 Riesz maps. Apply the log-viscosity chain rule at quadrature
   points, before averaging. Do not silently interpret these as temperature,
   composition, optimizer or reference-profile parameter derivatives.
5. Hold the reference profile independent of the three material-output controls
   through a prescribed Function sampler. Reuse the conservative exact-type
   residual VJP only; do not borrow the normalized rho0'/rho0 formula.
6. Admit only tested uniform Q2/Q1 boxes and surface/volume gauges inside the
   frozen fixed-mesh closed-boundary instantaneous forward envelope. Curved
   domains with rigid modes, hanging/periodic constraints, broad nonlinear
   models and time evolution retain their gates.
7. Pressure objectives/CBF/geoid, material-input chain rules, reference-profile
   inversion and optimization integration remain separate stages. Natural
   pressure-scaling checks here establish cancellation only for velocity seeds.
8. The quota pause interrupted M3a testing by explicit user request. Preserve
   its partial data separately; only a new complete suite can close this stage.

Open research: robust density-weighted Schur preconditioners at large density
contrasts; general distributed rank/rigid-mode detection; nonuniform control
spaces and Riesz solvers; reference sampler initialization/parameter pullbacks;
nonlinear/time-dependent state derivatives; broader boundary/gauge maps.

9. Require at least one uniform refinement: a single Q2/Q1 cell is not covered
   by the one-pressure-mode acceptance and may have additional pressure modes.
   Use exact native Box and Function dynamic types to keep the tested envelope
   explicit. Match forward material-output requests when sampling log viscosity.
10. A natural-scaling MPI case exposed a recursive/actual residual mismatch.
    Preserve the failed ordinary and tighter cheap-solver attempts, select the
    existing expensive preconditioner explicitly in the benchmark, and retain
    the strict actual-residual admission. No production solver default, RHS,
    operator, residual definition or acceptance threshold is changed. See
    initial_tolerance_rejections/README.md for all three configurations.

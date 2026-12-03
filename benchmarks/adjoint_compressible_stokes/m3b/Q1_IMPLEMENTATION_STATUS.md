# M3b Q1 implementation — active, 2026-12-03

The user selected option 1 after the fixed-state audit, specifically **continuous
Q1/CG1 density control**, and instructed completion of M3b before M3c.
Earlier fixed-state audit files remain historical evidence; their statements
about a pending control-space choice are superseded by this decision.

Required contract:
- Volume and boundary-support sampling/pullback belong to an objective-independent
  control-space component and accumulate into one Q1 coordinate dual.
- The actual total material density seen by native CBF must have a consistent
  shared-node trace. Validate it explicitly, including noncontinuous background
  density rejection; continuous perturbations alone are insufficient.
- M3a's validated P0 density/viscosity and regressions are unchanged. P0 viscosity
  remains permitted. P0/DG density coupled to CBF denominator is unsupported.
- Reverse compressible stress in state and direct eta, selected mean pressure,
  volume buoyancy, support density denominator, and actual shared-node semantics.
- Fixed-state FD/JVP/VJP first, then reduced Taylor, surface/CMB/mixed, nonzero
  targets/divergence/spatial density, MPI partition/scaling/constraints checks.
- Mutation tests must detect omitted stress correction and denominator seeds.
- Preserve the conservative forward baseline. Do not start explicit-compressibility
  implicitization or M3c before complete M3b acceptance.

Implementation now exists and is connected to the separately selected objective
`conservative CBF misfit`. Its parameters live in `Adjoint / Conservative CBF
misfit`; `Density control space = continuous Q1`, surface/CMB weights and target
functions are explicit. The conservative forward baseline remains unchanged.

Components:
- `Q1DensityControl`: separate FE_Q(1) DoFHandler; independent of temperature
  Dirichlet and pressure-gauge constraints; volume/support sampling and scatter;
  coordinate dual and consistent-mass L2 Riesz inverse.
- `ConservativeCBF`: positive physical state pullback, both compressible stress
  paths, pressure-mean reversal, volume density and support denominator covectors.
  Sparse communication to actual DoF owners validates total-density traces and
  selects one shared-node representative. Control pullback is tested across ranks.
- `ConservativeCBFControls`: combines direct material seeds and negative residual
  coefficient VJP into Q1 density and P0 additive/log viscosity controls.
- `ConservativeCBFMisfit`: positive objective seed, exact constraint transpose,
  one pressure scaling, unprojected gauge-invariance check and M2b transpose solve.
- `adjoint kernels`: keeps density nodal; exports separate Q1 density and P0
  viscosity CSVs instead of representing nodal density as cellwise kernels.

Completed numerical runs, each in Debug and Release:
- 9 control-space cases: volume/support pairing, constant mode, Riesz and MPI1/2/3.
- 81 independent native CBF fixed-state audit cases, including historical P0
  ambiguity diagnostics; smooth paths agree with production pullback.
- 30 fixed-state Q1/P0 cases, five separate material paths per case; 21 active
  denominator-omission mutations rejected. Nine interior directions have zero
  direct boundary sensitivity and are deliberately not counted as mutation kills.
- 241 complete reduced solves, 54 derivative groups; Taylor rates 1.981–2.052.
- 6 additional 3D partition/scaling/gauge cases; coordinatewise gradients agree.
- 8 admission refusals, including discontinuous **total** density with a continuous
  perturbation, and P0/DG density. P0 viscosity remains supported.
- Native exporter MPI3 checks: 25 Q1 rows and 16 P0 rows match independent reads.

Final acceptance also passed the unchanged M3a preservation regressions:
157 actual solves / 39 derivative groups and 7 refusals per build. The durable
`q1_validation` packet and `VALIDATION_Q1_2026-12-03.md` close this scoped M3b
acceptance. M3c has not started.

Memory prerequisite: the user identified the historical 80G process as the
desktop client. See `memory/INVESTIGATION_2026-12-03.md`; 0/300/3000 ASPECT cycles
show identical exit leak counts and at most 112 KiB post-warmup footprint range, while
the historical client root cause remains unresolved. Follow-up runs are guarded.

Build jobs=6. Runtime: /tmp/aspect-conservative-m3b-q1. Historical M3a and initial
M3b audit packets remain intact. No M3c work has started.

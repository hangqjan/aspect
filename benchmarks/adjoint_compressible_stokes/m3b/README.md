# M3b fixed-state CBF audit (diagnostic, production gate remains closed)

This directory audits the actual ASPECT CBF postprocessor after M3a. It adds a
benchmark plugin only. It does not change forward CBF, either Stokes spatial
discretization, existing incompressible code, or conservative objective admission.

## Exact map being differentiated

On selected boundary-layer cells the native postprocessor assembles the
unconstrained physical momentum residual

```
r_i = integral [2 eta (eps(phi_i):eps(u) - chi/3 div(phi_i) div(u))
                - p div(phi_i) - rho_b g.phi_i] dx
```

chi is the actual material compressible flag, including the 3D embedded 1/3
correction in 2D. The diagonal velocity-face mass M uses GLL quadrature.
The traction is t_i=r_i/M_i only for M_i>1e-15, otherwise zero. At temperature
support nodes the postprocessor writes

```
h_a = sigma * (-n_a.t_a - mean_boundary(p)) / ((rho_a-rho_ext) |g_a|)
```

sigma is -1 for backward-advection gravity orientation, otherwise +1. The
objective here is one half the squared misfit integrated with actual FE
interpolation of nodal h and nonzero target 0.05+0.1 sin(2 pi x). Top and bottom
are checked separately, including positive/negative density contrasts.

The diagnostic independently implements a JVP and its VJP, then compares them
with signed re-executions of the *native* BoundaryPressures and DynamicTopography
postprocessors at fixed Stokes state. Material coefficients are frozen with
respect to velocity/pressure. Volume rho, support rho, viscosity, exterior rho,
velocity, physical pressure and constant pressure shift can be varied separately.
No Stokes solve occurs between the signed observation perturbations.

## Reverse and ownership contracts

The objective is first assembled as a global owned nodal h dual. Each selected
support node is counted once by ownership, not once per adjacent face. Reverse
seeds are

```
bar_t_a = -sigma n_a bar_h_a / ((rho_a-rho_ext)|g_a|)
bar_mean_p = sum_a -sigma bar_h_a / ((rho_a-rho_ext)|g_a|)
bar_r = active(M) M^-T bar_t
bar_rho_a = -bar_h_a h_a / (rho_a-rho_ext)
bar_rho_ext = sum_a +bar_h_a h_a / (rho_a-rho_ext)
```

The selected-boundary mean uses the actual pressure quadrature and actual area.
Its transpose is added in physical pressure coordinates, without a projection.
The coefficient and state reverse of r uses the full compressible stress pair.
JVP/VJP dot products are checked independently; physical pressure seeds would
need their algebraic s_p map exactly once at a future production inverse entry.
This audit never passes a new CBF seed into that inverse.

The legacy boundary operator is tested in serial **only for state directions**,
with its established negative-seed and algebraic-pressure conventions explicitly
accounted for. It is not labelled a direct-coefficient test, and it is not used
as the conservative positive-seed implementation. Existing legacy code is kept
unchanged. Parallel legacy behavior is not certified by this audit.

Only a fixed mesh and fixed active mass mask are differentiated. The test data
record minimum active mass; threshold-crossing sensitivities, geometry, gravity
parameter derivatives and material Stokes-state dependencies are outside scope.

## P0 density trace gate failure

A separate test uses a genuine cell-local P0 density perturbation through
MaterialModelInputs.current_cell. Adjacent boundary cells can return different
rho directions at the *same* global temperature support node. The native CBF
code assigns h by repeated vector insertion, so the resulting trace depends
on its material sampling/write-selection graph.

The diagnostic records every candidate in trace-candidates-rank*.csv, including
CellId, global node, coordinate, base density, density direction, h, seed and
ownership. It intentionally also builds a first-owned-observation auxiliary
trace map. Its JVP/VJP are mutually transposes, but disagree with native CBF FD.
That disagreement is retained as a **failed P0 trace gate**, not repaired or
counted as successful differentiation of the native map.

For the tested partitions native serial/MPI finite differences agree closely;
this is not evidence that native CBF is nondeterministic. The actual finding is
that the presumed P0 trace/gradient contract is not the native insertion graph,
and that a partition-independent physical control trace has not been specified.
A derivative of a particular last-writer graph could in principle be built,
but would require explicitly accepting that graph as the control definition.

## Next control-space decision

The following concrete choices were presented to the user; none is silently
installed by this audit:

1. Continuous FE density control (recommended): rho perturbations have a single
   trace, and volume plus support covectors scatter into the same unconstrained
   scalar control space. Define its own mass/Riesz map; do not identify it with
   the physical temperature state or inherit temperature Dirichlet constraints.
   M3a's independent P0 controls remain available for its velocity-only workflow.
2. Retain P0 density and explicitly define boundary trace weights/selection.
   This requires pairing that exact sampler with the forward control evaluation,
   including MPI ownership. A new opt-in trace choice must preserve the default
   native CBF behavior; no unapproved averaging or last-writer replacement.
3. Initially admit only viscosity/state paths and keep density-control CBF closed.
   This still requires the compressible/sign/mean fixes and reduced tests before
   opening any production objective.

After the decision: extract a separately typed positive-seed CBF operator with
owned outputs and call-scoped ghost views; accumulate direct and implicit paths
separately; validate log/additive eta and the chosen density space with reduced
Taylor tests, surface/CMB/mixed objectives, scaling/gauge and MPI. The existing
legacy objective must not be reinterpreted globally. No CBF/geoid/time gate is
opened by fixed-state audit results alone.

## Reproduction

Build the matching plugin with ASPECT_SETUP_PLUGIN and -j 6, then run
`python3 benchmarks/adjoint_compressible_stokes/m3b/run_audit.py --build debug`
and the Release counterpart. --quick is a separate development subset.
The frozen material and state mutation are test-only; ScopedSimulatorState and
explicit coefficient/cache restoration return the original state on exit.
Final raw inputs, logs, summaries and candidate traces belong in validation/.

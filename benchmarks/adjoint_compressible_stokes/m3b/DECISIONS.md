# M3b audit decisions — 2026-12-03

- Advance from the accepted M3a stage into fixed-state CBF auditing before
  changing objective admission. Preserve all prior stages and their manifests.
- Differentiate the actual nodal/GLL/mass-mask/mean-pressure chain, including
  compressible 1/3 strain correction, signed contrast and backward-advection sign.
  Verify physical JVP and VJP before applying any pressure scale or solver.
- Compare actual native postprocessor re-executions at frozen state. Do not
  manufacture a surrogate forward map or repair its gradients by projection.
- Preserve the legacy negative-seed convention and its incompressible gate.
  A demonstrated compressible mismatch does not invalidate its originally
  supported incompressible model; it prevents blindly reusing it for conservative CBF.
- Count smooth coefficient/state checks separately from the intentionally failing
  P0 density trace experiment. A dot-product test on an assumed trace graph is
  insufficient when that graph differs from native insertion semantics.
- Retain native forward behavior. Ask for the scientific control-space choice
  before implementing continuous-density controls, a P0 trace selector, or a
  viscosity-only initial envelope. The unresolved choice affects the inversion
  variables and sampler, not merely an iterative solver implementation detail.

Status: diagnostic fixed-state stage only. Production CBF, reduced CBF gradients,
P0 density trace acceptance, harmonic/geoid and time evolution remain closed.

## User decision: continuous Q1 density

The user selected option 1 and explicitly requires CG1/Q1 density, actual total
material trace validation, objective-independent volume/support sampling and
pullback, preserved M3a P0 controls and unrestricted validated P0 viscosity,
complete state/direct CBF paths, fixed-state then reduced/mutation tests, MPI/
constraints/scaling checks, and explicit refusal of P0/DG density denominator.
The earlier pending-choice status is historical. Implementation is active;
production admission remains closed until the complete M3b gate passes.

## Q1 acceptance supersedes the earlier gate

The separate `conservative CBF misfit` objective now passes the complete scoped
Q1 acceptance documented in `VALIDATION_Q1_2026-12-03.md`. Per build: 9 space,
81 native fixed-state audit, 30 combined material FD, 241 reduced solves / 54
derivative groups, 6 additional 3D partition checks, 8 refusals, native MPI3 CSV
export, and the unchanged M3a 157-solve / 7-refusal regression. Correction and
denominator omission mutations fail. Full data live in `q1_validation/`.

This opens only the frozen uniform Box Q2/Q1, closed impermeable Q1-total-density
contract. It does not open P0/DG density in the CBF denominator, hanging meshes,
time/nonlinear derivatives, other boundaries/geometries or M3c. P0 viscosity
and M3a P0 density remain supported in their existing workflows. The original
normalized default and conservative forward residual were not changed.

The reported 80G process was the desktop client, not ASPECT. Bounded ASPECT
stress and regressions are stable, but the old client process is unavailable;
its root cause remains unresolved. Use file-backed output and bounded test
monitoring, never silently terminate the app or claim a client leak was fixed.

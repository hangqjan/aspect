# M3b-curved decision log — 2026-12-03

## Latest instruction: investigate the existing native graph first

New curved forward discretization is on hold. Separate numerical accuracy from
discrete-adjoint consistency; model native normalization, fixed-gauge CBF and
the actual recorded insert trace. Do not require native CBF gauge invariance.
See [current evidence and issue classification](../ADJOINT_CONSISTENCY_2026-12-03.md).
The earlier candidate designs below are retained as independent forward-method
research and do not automatically block native adjoint development.

## Earlier candidate-design decision

The user selected a separately enabled experimental curved CBF observation
discretization. Preserve the native default and accepted Cartesian baseline.
This is independent of M2-shell's Stokes pressure-nullspace issue.

Investigate local pressure-mean removal **before** traction recovery, separately
for surface/CMB, without changing global solution or subtracting the mean twice.
Compare analytic radial normals and consistent-boundary-mass recovered normals.
Define one explicit shared-DoF trace, additive reduction and owner rule.
Keep raw residual, mass inverse, contraction and mean-map diagnostics separate.
Implement the matching JVP/VJP, including mean transpose, compressible strain,
viscosity, volume/support density and denominator paths.

These are candidates, not accepted algorithms. Required gates and current
numerical evidence are in [the checkpoint](../SHELL_CHECKPOINT_2026-12-03.md).
No new curved observation implementation or production admission exists yet.

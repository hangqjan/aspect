# Decision log

## D1 — 2026-12-03: explicitly optional conservative spatial discretization

The user selected option 2 after reviewing the M2a compatibility and actual
forward-solve evidence. Authorization covers an independently selectable
forward discretization, its paired derivatives and acceptance tests. It does
not authorize silent projection of normalized loads or changing the default.

Decision: `Formulation / Reference density discretization` has default
`normalized` and opt-in value `conservative weak form`. Both retain
`Mass conservation = implicit reference density profile`. This selection
concerns finite element testing of mass flux, not time/Picard explicitness.

## D2 — term ownership and mathematical distinction

The base assembler retains the momentum stress, pressure gradient and body
force. It omits its normalized divergence block only in the new mode. A
separate exact-type assembler owns the full conservative block
`s_p integral rho0 grad(q).u`. No cancellation of a previously assembled base
block is used in the production implementation.

Continuously, positive rho0 makes `div(rho0*u)=0` equivalent to the normalized
equation. Discretely, `rho0*Q_h` generally differs from `Q_h`; the two test
spaces therefore define different finite-dimensional equations. The former
experimental cancellation operator and its data remain historical evidence,
not an adjoint-only modification of the original forward model.

## D3 — derivative and inverse contracts

The new exact-type registry entry has its own reference-density VJP:
`s_p grad(ell_p).u JxW`. Its depth-derivative covector is independent. A missing
pressure-gradient cotangent is invalid and fails before output mutation.
The normalized ratio/depth VJP remains separate.

A read-only, serial, at-most-1000-DoF diagnostic transpose inverse verifies
actual analytic left/right modes and a normalized mean functional, solves
the bordered transpose, and checks its true residual. This is not M2b.
The legacy symmetric adjoint inverse explicitly rejects the new discretization.
Production instantaneous adjoint admission is unchanged.

## D4 — envelope and release sequence

Frozen coefficients, fixed mesh, closed homogeneous impermeable boundaries,
continuous mixed pressure, instantaneous assembled AMG only. Melt, Newton,
time evolution, averaging, additional RHS, dilation and unsupported solver/
boundary choices are rejected. No new RHS projection or residual correction
is introduced. Normalized incompatibility and false-convergence examples
remain in the suite as explicit diagnostic outcomes.

First accept manufactured velocity/pressure/mass convergence, actual nullity,
reference VJP, scaling/gauge and raw/final residual audits in both builds.
Only then proceed to distributed M2b and M3a velocity objectives. CBF/geoid,
time-dependent replay and broader material/boundary models retain their gates.

## Open work after this gate

Distributed gauged FGMRES and preconditioning; production forward-state
residual certificates at the adjoint boundary; M3a control-space/Riesz and
additive/log material reduced gradients; nontrivial/hanging/periodic constraint
acceptance; broader geometry/quadrature and density contrasts. The manufactured
3D convergence family is extruded, with additional general 3D local VJP and
frozen-state tests, and should not be described as a general 3D convergence proof.

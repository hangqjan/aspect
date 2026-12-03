# Instantaneous compressible adjoint prototype

This explicitly loaded benchmark plugin is the first native-shell end-to-end
implementation. It does not change ASPECT production defaults or relax the
existing Cartesian workflow guards. Validation results are recorded separately;
building this plugin alone does not constitute acceptance.

The supported version has now passed the end-to-end checks and synthetic
inversion: [validation report](VALIDATION_2026-12-03.md), including failures,
residuals, sensitivity and memory measurements.

## Supported scope

3D native spherical shell, radii 0.5 and 1, default 96-cell coarse mesh with two
radial layers, uniform Q2 velocity/temperature and continuous pressure, fixed
mesh and serial MPI partition, homogeneous no-slip on both boundaries. Density
is a continuous Q1 physical control including its boundary trace; viscosity is
P0 additive or logarithmic. Material dependencies on the Stokes state are
frozen. Gravity and the independent prescribed reference-density profile are
fixed. The forward continuity option is the already accepted conservative weak
form. Native pressure normalization, pressure coupling, CBF recovery, and
shared-node writes remain unchanged. The PRM selects surface normalization.

The small bounded serial transpose backend factors the existing bordered
transpose problem directly, without modifying the primal solve. It records
both augmented and raw transpose residuals, the actual right-mode RHS pairing,
and the gauge multiplier. A nonzero raw residual is never described as an exact
unbordered transpose solution or hidden by a projection. The prototype uses an
explicit fixed pressure scale, tested at multiple values. This backend is
limited to 3,500 free unknowns; distributed/scalable support is future work.

A conditional check was triggered by an actual reduced viscosity-gradient
failure: the limiting surface-topography derivative error was about `1.6e-8`,
although all fixed-state CBF paths passed. In this specific mass-preconditioned
solver, pressure updates preserve the viscosity-weighted mass representative
to inner-solve accuracy. The prototype therefore uses
`H = M_p*1 / (1^T M_p 1)` and differentiates the single constraint
`H^T(p_pre - p_initial)=0`. The physical initial pressure is prescribed zero
before native initialization normalization and is asserted by the fixture.
Only the derivative of this scalar constraint is added for viscosity controls.
The actual forward representative defect is recorded in `representative.json`.
This is a restricted, experimentally validated model of representative
selection, not reverse propagation through Krylov iterations. Set environment
`PROTOTYPE_REPRESENTATIVE=mean` for the retained omission/mean-border ablation.

## Computational graph

`native Stokes solve -> native pressure normalization -> native CBF -> geoid`

The reverse graph applies native CBF's actual insert-write map transpose,
normal contraction, density denominator, lumped boundary-mass inverse
transpose, boundary pressure-mean subtraction transpose, velocity/pressure
state derivatives and direct viscosity/body-density derivatives. Both the
velocity and direct-viscosity derivatives include the compressible strain
correction. The normalization transpose is applied to the combined physical
state seed once, before homogeneous constraint elimination and the single
physical-to-algebraic pressure scaling conversion.

For geoid, the volume density path and surface/CMB topography paths share the
same coefficient seed. The native geoid quadrature (two points per coordinate)
differs from CBF volume and boundary-density-average quadrature (three). The
native geoid boundary-average-density contrast is a separate derivative path
from the CBF nodal density denominator. Surface contrast is inside-minus-above;
CMB geoid contrast is below-minus-inside, whereas native CBF uses
inside-minus-exterior at both boundaries. The code preserves these signs.

The material sampler uses the same Q1 field when a native postprocessor supplies
positions without `current_cell`. Volume and boundary sample covectors are
accumulated into the same Q1 control space. No P0 density trace is silently
chosen. P0 viscosity does not require continuous traces.

The shell fixture requires the exact known continuous analytic+CG1 material
type. Its shared-node value check allows `4096*machine_epsilon` relative
rounding from curved real-to-unit inversion, and records the actual maximum
range. The former Cartesian `128*machine_epsilon` check rejected a mathematically
continuous synthetic truth with only `1.75e-13` absolute trace range. This
prototype-only floating-point bound does not change sampling or its transpose,
does not permit P0/DG density, and does not change the Cartesian guard.

## Reproduce

Configure with `cmake -S . -B /tmp/prototype-build -DAspect_DIR=...`
and build with at most six CPUs. Use the same Debug/Release configuration as
the ASPECT executable. Then run:

```sh
python3 ../m3b/memory/guarded_run.py --output /tmp/prototype-memory --timeout 1200 -- \
  python3 run.py --aspect /absolute/path/to/aspect \
  --plugin /absolute/path/to/libinstantaneous_compressible_prototype.release.so \
  --output /tmp/prototype-results --suite all
```

The fixed-state suite calls the real native postprocessors after every
perturbation. It excites nonzero velocity divergence and tests six derivative
paths plus omission mutations. The reduced suite re-solves the native forward
problem for every perturbation, uses nonzero observations, and tests viscosity,
density, and mixed directions for surface, CMB, mixed topography and surface,
CMB, full geoid. The declared central-difference acceptance is absolute
`1e-9 + 1e-5*abs(directional_gradient)` and Taylor order greater than 1.8 above
noise. Failed data are retained and are not converted into passing results by
loosening these criteria. Two central differences with a 2:1 step ratio and
Richardson extrapolation distinguish finite-step truncation from missing
derivatives. The raw central differences and extrapolated result are all
retained. Sensitivity cases vary initial pressure, solver
tolerance and pressure scaling. The inversion fits two Q1-density basis
amplitudes from full native geoid synthetic observations on the same mesh.

## Known limitations and deferred work

Initial pressure is part of the specified representative convention: arbitrary
initial-pressure invariance is not claimed. A +/-0.1 initial shift changes some
viscosity directional gradients more than the declared tolerance, although
changing solver tolerance or pressure scaling has much smaller effects. The
supported benchmark therefore fixes the initial physical pressure to zero.

Native curved-shell normalization may increase the physical forward residual;
native CBF is gauge dependent and its selected normal trace can change across
MPI partitions. These are retained forward limitations, not automatically
adjoint blockers. Fixed-partition consistency and end-to-end gradient error
determine prototype acceptance. General pressure representative pullback and
right-nullspace analysis are conditional debugging tasks only when numerical
gradient failures implicate them. No claim is made for different partitions,
free-slip constraints, adaptive meshes, discontinuous density denominators,
time dependence, nonlinear rheology, explicit compressibility implicitization,
or self-gravity. No new curved CBF discretization is introduced.

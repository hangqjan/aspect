# M2b: distributed conservative transpose inverse

This stage follows the native forward acceptance in
[conservative_acceptance](../conservative_acceptance/README.md). It does not
alter either forward discretization or project a primal RHS.

For the actual scaled, constrained free matrix K, the positive-seed inverse is

```
[ K^T  F ] [psi] = [j]
[ Z^T  0 ] [ nu]   [0]
```

F is E^T times the actual surface/volume normalization mean, integrated with
ASPECT's pressure quadrature and normalized by that same measure. Z is the
unit constant-pressure left mode. The solver checks K n_p and K^T n_p, the
homogeneous constraints, F^T n_p=1, and the exact native assembler types.
Completeness of these modes is established by the preceding SVD experiments
on the benchmark meshes, not by these two mode checks on arbitrary meshes.

The FGMRES preconditioner uses the existing primal velocity AMG and the
viscosity-weighted pressure mass matrix. The latter is a baseline Schur
approximation; it is not asserted to be an optimal rho0-weighted conservative
Schur preconditioner. The scalar border is inverted inside the preconditioner.
The true augmented residual is recomputed independently before committing the
caller-owned output; residual replacement can restart the Krylov solve but
never changes K, j, or the physical forward RHS. No simulator state is swapped.

The initial API requires an accepted conservative primal assembly and built
preconditioners. The objective workflow remains separately gated. Raw pressure
seeds are legal and can produce nonzero nu; velocity and gauge-invariant
pressure seeds should give nu near zero. Algebraic pressure seeds include the
physical-to-algebraic pressure scale. Returned psi is an algebraic residual
cotangent; it must not be interpreted as physical pressure without its map.

`run_checks.py --build debug` and `--build release` compare actual serial and
MPI-2 solves with independent SciPy bordered inverses, including surface and
volume gauges, 2D/3D meshes, varying pressure scales and reference profiles.
Every case also checks zero seed, collective atomic rejection of bad tolerance,
wrong gauge and a one-rank NaN seed, and unchanged primal matrix/RHS/state.
The native acceptance plugin is only an observer/material fixture; neither
plugin replaces forward assemblers. Build this plugin with ASPECT's normal
`ASPECT_SETUP_PLUGIN` CMake function after building the matching executable.

MPI-specific regression lessons: assemble sparse boundary functionals in a
collectively established Add phase even on ranks with no boundary faces; write
the one-entry scalar border collectively, including empty owner partitions;
compute global norms from owned vectors, never from ghosted forward views.

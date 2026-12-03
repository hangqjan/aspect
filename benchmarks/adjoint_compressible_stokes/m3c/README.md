# M3c initial shell audit — checkpoint 2026-12-03

M3b is accepted within its Box scope. M3c is **not accepted**, and no production
gate has been opened. Only new benchmark files were added in this stage; the
archiver verifies every source hash in the accepted M3b packet.

## Completed independent density-map audit

The new test-only frozen material uses smooth positive total density and
viscosity on a native full 3D shell, inner/outer radii 0.5/1, radial gravity 1,
fixed mesh, no-slip inner/outer boundaries, conservative reference density
`exp(0.8*depth)`. The default coarse mesh refined once has 768 cells and 28,690
DoFs. No additional forcing, RHS projection or residual correction was added.

Debug and Release each run MPI 1/2 × surface/volume gauge (four cases).
Degrees 2–4 use the actual native density geoid operator, an independently
written volume integral with matching quadrature and harmonic convention, and
an independently assembled pointwise kernel scattered into the existing Q1
control space. Actual density perturbations are sampled from that same Q1 field.
Coordinatewise Q1 duals are compared across partitions and gauges.

Representative serial results:
- Native coefficient vs independent integral error / G: 1.283e-15.
- Native finite-difference contraction: -0.00738071404066.
- Q1 sample/scatter contraction: -0.00738071404227.
- Reusing the native P0 cell-average kernel: -0.00705924223403, error 3.215e-4.

The P0 transpose correctly describes its declared P0 control; its error here
demonstrates why it must not be reinterpreted as a Q1 density derivative.
This is a fixed-state **density observation** audit, independent of the Stokes
state. It is not a reduced-objective or boundary-topography acceptance.

## Shell forward gate fails

Every case retains the actual estimated residual/tolerance and independently
evaluated assembled residual before and after native pressure normalization.
The pre-normalization state is copied at `post_stokes_solver`; all subsequent
actions are diagnostic and do not alter the forward state or load.

Representative Debug serial surface gauge:

| Quantity | Value |
|---|---:|
| Solver estimate | 5.39514e-14 |
| Actual requested tolerance | 1.12768e-13 |
| Pre-normalization true residual | 1.52907e-13 |
| Post-normalization true residual | 2.47639e-6 |
| Norm of K acting on constant pressure candidate | 6.89709e-4 |
| Norm of K transpose acting on constant pressure candidate | 5.03939e-14 |
| Candidate constant-left pairing with RHS | 0 |
| Scaled constant pressure shift | 0.00359048867204 |
| Error in Δresidual = shift × K(constant pressure) | 1.26285e-16 |

Volume normalization also fails (serial post-normalization residual about
2.14707e-9). Release reproduces the issue. Thus a constant-pressure shift changes
the **actual discrete** residual on this curved mesh. The residual-difference
identity isolates that effect to near machine precision. Before normalization,
the true residual already slightly exceeds tolerance despite the smaller solver
estimate; this also remains visible.

Curved geometry/quadrature is a hypothesis for the nonzero right action, not
yet a demonstrated root cause. Actual left/right nullity, their full bases and
the corresponding theoretical residual floor have **not** been established.
The zero pairing above is only one candidate-mode diagnostic. The Box pressure
border cannot be assumed valid on this shell, and simply subtracting a constant
pressure in the adjoint would not resolve the forward residual problem.

The test driver returns success for the isolated density map only. Its summary
explicitly records `shell_primal_gate_passed=false` and
`complete_M3c_acceptance=false`. Never count process exit 0 as M3c acceptance.

## Further shell diagnostics

After the user asked to continue, a serial refinement-zero shell was exported:
1896 free DoFs. An independent dense SVD (peak process-tree RSS 227 MiB) finds
one left and one right null direction, with smallest singular value 1.40e-17
and next singular value 0.1698. The corresponding theoretical residual floor
is 1.68e-18. The constant-pressure vector is within 6.24e-14 of the left null
space but has distance 0.002737 from the right null space. Native normalization
raises the independently reconstructed residual to 1.08103e-4. These facts
apply to this small matrix; the refined shell's full nullity is still unproven.

Independent pressure coupling integration matches the native QGauss(3) block to
8.07e-14. The shell uses MappingQ(4) (`source/simulator/core.cc`). On the small
shell, divergence/gradient integration-by-parts defects for QGauss orders
3/4/5/6 are 0.09893, 2.858e-4, 2.738e-7 and 6.048e-13 respectively. QGauss(6)
integrates the mapped Q2/Q1 pressure coupling's polynomial cofactor products
to roundoff. This explains the right-constant-mode defect without blaming RHS
compatibility. The native matrix and load are never replaced in this analysis.

Two **test-only** assembler prototypes separately use direct pressure gradients
at QGauss(3), or divergence-form pressure coupling at QGauss(6). Both remove the
normalization-induced blowup. In Release at requested relative tolerance 1e-12,
each passes 2/4 true-residual gates; remaining serial cases still fail near
floating-point accuracy. Those failures are retained. A separately named 1e-10
comparison passes 4/4 for each prototype while native pressure coupling fails
4/4 under the same tolerance. This comparison does not revise the original
1e-12 acceptance or enable production. No RHS projection/correction is used.

## Curved native CBF has its own failed gate

On the QGauss(6) pressure prototype at 1e-10, the actual forward state passes
its true-residual gate, but native CBF is not pressure-gauge invariant:
holding velocity and material fixed, a physical pressure shift of 0.001 changes
the topography with maximum derivative 0.01547967149. Both boundary pressure
means shift by 0.001 as expected. Debug/Release and MPI1/2 reproduce this result;
the original state and both native postprocessor caches are restored afterward.
Thus forward solver repair alone is insufficient for the boundary observation.

Each shared boundary node has a unique Q1 total density, but adjacent mapped
faces have normal traces differing by up to 1.120e-6. Native candidate CBF values
at one node differ by up to 1.004e-8; actual serial/MPI2 written values differ
by up to 2.284e-9. Surface vs volume gauges yield a maximum native topography
difference of 0.03240. Do not equate total-density continuity with a unique
curved-face recovery graph or reuse the flat Box pullback without verification.

The user subsequently selected an explicitly optional curved CBF observation
discretization and split the work into M2-shell, M3b-curved, M3c-volume and
M3c-full. See `../SHELL_CHECKPOINT_2026-12-03.md` for the authoritative current
decision and remaining gates. Density-map work is independent of curved CBF.

## Historical next-work list (superseded)

The latest user decision prioritizes the native instantaneous adjoint prototype;
see [current implementation and scope](../instantaneous_prototype/README.md).
The following numerical-research list is preserved as history. It is not a
mandatory gate for native CBF derivatives or M3c-full. Right-nullspace causes
and solver-representative pullback are conditional debugging tasks only.

Runtime is `/tmp/aspect-conservative-m3c`; the initial durable evidence is
`density_validation/`, generated by `archive_density_audit.py`.
The newer checkpoint records the final quota readout and pause after saving.

1. Extend the completed coarse SVD audit to validated shell refinement and
   rigid-mode/boundary variants. Do not densify the 28,690-DoF fixture.
2. Complete geometry/mapping and quadrature convergence experiments and choose
   an explicit shell forward discretization; compare normalization before/after.
   Preserve
   the original normalized default and accepted conservative Box baseline.
   No projection or correction is authorized to hide a failed residual.
3. Decide and validate a shell forward discretization/gauge contract before
   extending M2b or removing conservative workflow geometry guards.
4. Validate curved native CBF normals, mass mask, shared support nodes, total
   density traces, pressure means, direct/state paths and actual nullspaces.
5. Add objective-independent pointwise density-geoid sample covectors with Q1
   pullback, boundary contrast/average-density VJPs and harmonic boundary maps.
6. Only then add nonzero-target density/surface/CMB/mixed geoid objectives,
   reduced Taylor, mutations, scaling/gauge and MPI checks, preserving M3a/M3b.
   Self-gravity, time dependence and explicit-compressibility implicitization
   remain out of scope.

Run all batches through `../m3b/memory/guarded_run.py`; log to files, use at most
six compilation CPUs. Client 80G root cause remains unresolved.

A test-harness MPI collective bug (norms evaluated only in rank-zero JSON output)
was corrected by evaluating the reductions on every rank before output. Its
failed logs are retained under `failed-mpi-harness`; it is separate from the
reproduced scientific normalization failure.

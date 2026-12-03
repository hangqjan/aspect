# M2-shell — active investigation, not accepted

Latest scope: forward numerical-method research is separate from native
discrete-adjoint consistency. The pressure-normalization transpose and actual
solver-selection investigation live in `../adjoint_consistency/`; see
[the current classification](../ADJOINT_CONSISTENCY_2026-12-03.md). Do not use
all the accuracy findings below as automatic blockers for every adjoint path.

Keep native QGauss(3), pressure-gradient and overintegrated-pressure prototypes
separate. No production default has changed. See
[the checkpoint](../SHELL_CHECKPOINT_2026-12-03.md) for analysis and evidence.

`run_case.py` creates distinct attempt directories under `/tmp/aspect-m2-shell`.
Use `--phase assembly-only --boundary free-slip --export --build release` for
a small actual constrained matrix; this does not solve a primal problem.
`../m3c/analyze_matrix.py` uses independent SciPy SVD and dense size guards.

`constraint_audit.h` checks nodal and face-interior impermeability and the
condensed integration-by-parts boundary functional. Native manifold-normal
constraints at support points do not guarantee its vanishing on curved
free-slip faces. Do not silently drop that boundary term or interpret low
solver residual as proof of physical boundary mass conservation.

Mapping-degree/refinement/MPI studies and strict forward acceptance remain
unfinished. Preserve 1e-12 failures; 1e-10 results are engineering comparisons.

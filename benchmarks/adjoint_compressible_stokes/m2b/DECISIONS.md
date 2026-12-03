# M2b decisions — 2026-12-03

1. Implement a new conservative-only distributed bordered transpose inverse.
   Keep the legacy symmetric inverse and its tests unchanged. The new method
   borrows preconditioners and assembled data without replacing simulator state.
2. Solve the border explicitly rather than projecting the objective seed.
   A raw pressure seed may have a nonzero gauge multiplier. This is the
   derivative of a specified gauge, not a repair of an incompatible forward
   load. The normalized forward compatibility diagnostic remains separate.
3. Recompute the full augmented residual before publishing a result. Report
   both the Krylov estimate and the independent actual residual. Krylov
   residual replacement changes the iterative approximation, not the physical
   residual definition, operator, or right hand side.
4. Construct pressure means from the actual normalization quadrature and its
   own measure. Do not silently substitute global_volume or a velocity-rule
   shape integral for an arbitrary geometry's normalization rule.
5. Use the existing viscosity-weighted pressure mass as the first conservative
   Schur approximation. Improved density weighting/robustness at large density
   contrast remains research work; the current tests do not establish mesh-
   independent convergence or arbitrary-contrast scalability.
6. Scope: the forward frozen-coefficient envelope plus verified nonsingular
   velocity block and a single pressure null mode. The production method
   checks the proposed modes, while independent small-matrix SVD establishes
   their completeness only for the tested meshes. Rigid-mode curved domains,
   periodic/hanging constraints and arbitrary solver configurations remain
   outside the accepted objective workflow.
7. M3a must provide its own primal true-residual admission check, positive-seed
   sign convention and explicit P0 material-control dual/Riesz maps before
   opening a velocity-only workflow. No CBF/geoid, time evolution, or material
   input/control chain is enabled by M2b alone.

# M3c-volume

Independent volume-density geoid work may proceed before curved CBF acceptance.
The streaming `DensityGeoidOperator` primitive and 96 fixed-state FD checks are
complete; full objective wiring and reduced tests are not accepted yet.

Nonzero coefficient observations, squared-loss seed and observation-only Taylor
tests have now been added. They do not re-solve the primal at every perturbation;
the test density law is explicitly independent of Stokes state. Native-graph
results and scope limits are in [the current report](../ADJOINT_CONSISTENCY_2026-12-03.md).

See [the checkpoint](../SHELL_CHECKPOINT_2026-12-03.md) for mathematics, source
paths, test evidence and remaining gates. Current test harness remains in
`../m3c/`; historical packets are not moved or overwritten.

# M3c-full — native instantaneous prototype

Current implementation and acceptance are tracked in
[the instantaneous prototype](../instantaneous_prototype/README.md). It combines
native volume-density, surface and CMB geoid paths with the complete native CBF
VJP and pressure-normalization transpose. Its first supported scope is serial,
fixed coarse shell, frozen material-state dependencies and a specified pressure
gauge. It is an explicitly loaded runnable benchmark/optimization plugin;
existing generic production workflow guards and defaults remain unchanged.

The scoped prototype is now validated: [18 reduced Taylor groups and synthetic
inversion results](../instantaneous_prototype/VALIDATION_2026-12-03.md).

## Historical restriction

Surface/CMB topography geoid production paths remain closed because the complete
native solver/normalization/observation graph and its adjoint have not been
implemented and validated. Forward quadrature/recovery improvements are separate
research; their completion is not an automatic prerequisite. M3c-volume's direct
density tests alone do not open this workflow. Self-gravity and time/explicit
compressibility extensions remain out of scope.

The investigation below is preserved as the evidence that motivated this work:
[native-graph investigation](../ADJOINT_CONSISTENCY_2026-12-03.md).

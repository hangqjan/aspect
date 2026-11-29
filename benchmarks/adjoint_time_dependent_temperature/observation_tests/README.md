# Terminal volume-observation acceptance fixtures

This directory closes the basic function versus structured-data acceptance
gate for terminal temperature and `llsvp` composition objectives. It does not
generate a twin experiment and it does not use any in-memory observation API.

The paired inputs are `temperature_function.prm` / `temperature_file.prm` and
`composition_function.prm` / `composition_file.prm`. Each pair shares one
physics fixture; only the observation representation changes. The terminal
forward fields are constants (`T = 1/2`, `C_llsvp = 3/8`), so the truth target
does not need a separate forward run. The perturbed data sets use `T = 1/4`
and `C_llsvp = 1/8`.

Every structured file is a 3x3 Cartesian grid containing a deliberately
incorrect `decoy` column before the selected named column. Constants are
exactly represented by the grid interpolation and the continuous Q2 fields,
so the expected interpolation error is zero; the driver reports the sampled
target error before execution.

After building an executable with the read-only terminal-seed diagnostics
seam, run:

```
python3 benchmarks/adjoint_time_dependent_temperature/observation_tests/run_volume_observation_equivalence.py \
  /absolute/path/to/aspect
```

The default run executes every function/file × truth/mismatch case in serial
and with two MPI ranks. It reconstructs seed vectors by global DoF index,
checks objective and norm equivalence, checks that only the selected block is
nonzero in mismatch cases, verifies that each run records exactly one existing
terminal objective evaluation, and runs the six focused negative fixtures.

The negative cases cover a missing file, missing data column, invalid data
metadata, unsupported Cartesian slicing, invalid observation source, and
invalid file format. They intentionally assert stable diagnostic substrings
rather than complete error transcripts.

Future twin workflow: Run A may export a terminal reference and convert it
offline to ASPECT structured observation data; Run B reads that persisted file
through `Observation source = file`. A visualization-output-to-structured-data
converter is intentionally future tooling and is not implemented by this suite.

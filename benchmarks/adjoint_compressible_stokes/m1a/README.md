# M1a Stokes strain and assembler inventory

This is the first implementation gate of the 2 December 2026 compressible
adjoint design. It adds identification and diagnostics, without enabling a
compressible adjoint solve or changing the production Stokes integrands.

The pure `stokes_strain_pair` helper uses the three-dimensional constitutive
correction in both dimensions. Unit tests compare it to an independent explicit
3D embedding, including the 2D identity fixture, pure shear and deterministic
random symmetric tensors.

`StokesTermInventory` records the actual forward lists after assembler signals
and initialization. It retains list order, exact dynamic type, occurrence and
multiplicity, physical/auxiliary domain, stable identification/version and
manager reset generation. The registry identifies the standard base, compressible
strain, implicit-reference-density and pressure-compatibility terms, and records
the two standard preconditioner terms separately. Other types and unverified
options inside the base assembler produce diagnostic issues. Recognition does
not establish derivative support. Unknown terms do not change forward behavior.

The snapshot owns values and instance identity tokens, not assemblers or VJP
adapters. `matches()` checks the originating manager, generation, list boundaries
and instance identities. It does not validate material, coefficient, geometry or
sampling epochs. Those are later gates. The canonical diagnostic representation
contains no addresses; RTTI names are comparable within one executable, not
portable plugin IDs. MPI comparison is an explicit collective diagnostic and is
not added to ordinary forward setup.

## Unit checks

From a built ASPECT directory:

```sh
./aspect --test '[stokes-inventory]'
mpiexec -n 2 ./aspect --test '[stokes-inventory]'
```

Both dimensions are exercised in each run. The tests cover insertion,
replacement by an unregistered subclass, duplicate occurrences, list movement,
reset invalidation, internal base options, registry conflicts and deliberately
different inventories across ranks. A subclass is not recognized by inheriting
from a registered base; it needs its own exact-type registration.

## Real signal integration and forward comparison

Configure and build the fixture with the same ASPECT build as the executable:

```sh
cmake -S /path/to/aspect/benchmarks/adjoint_compressible_stokes/m1a \
  -B /path/to/m1a-plugin -D Aspect_DIR=/path/to/aspect-build \
  -D CMAKE_BUILD_TYPE=Release
cmake --build /path/to/m1a-plugin -j 2
```

Use the shared-library filename reported by the build:

```sh
python3 /path/to/aspect/benchmarks/adjoint_compressible_stokes/m1a/run_inventory_check.py \
  --aspect /path/to/aspect-build/aspect \
  --plugin /path/to/m1a-plugin/libadjoint_stokes_inventory.release.so \
  --workdir /path/to/new-results --ranks 1
```

Run with `--ranks 2` and a different new results directory for MPI. The driver
runs both 2D and 3D incompressible boxes, with and without a signal-injected
unknown zero-contribution assembler. It verifies capture after actual plugin
initialization, agreement across ranks and equality of all forward statistics
between probe-off and probe-on runs. Its output directory must be new; it never
deletes or overwrites existing results.

This fixture deliberately continues forward with an unknown term to prove that
M1a is read-only. Future adjoint capability validation must reject unsupported
residuals before producing a gradient. Current incompressibility checks remain.

## Next gate

M1b adds local coefficient VJPs using arbitrary residual cotangents and a fixed
sign convention. M2 separately establishes free-space transpose actions,
left/right nullspaces, compatibility, scaling and gauge before a compressible
production workflow can be opened. No such numerical support is claimed here.

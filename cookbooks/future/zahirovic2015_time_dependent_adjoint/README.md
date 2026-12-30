# Zahirovic 2015 time-dependent temperature-adjoint pilot

This directory is the fixed-mesh qualification path for a 10 Ma spherical-shell thermal model constrained by present-day tomography-derived temperature. It preserves the Zahirovic 2015 GPlates surface motion but does not reuse its latent-heat material model, radiogenic heating, composition, AMR, or iterated nonlinear solve. Each of those is outside the present time-dependent adjoint's validated transpose.

## Tomography target

Generate the terminal observation once; it is not part of the forward state:

```bash
python3 cookbooks/future/zahirovic2015_time_dependent_adjoint/prepare_tomography_temperature_observation.py \
  /scratch/usr/bbkhangq/runs/aspect-time-dependent-zahirovic2015-adjoint/input/tomography_temperature_observation_273_2273.txt \
  --reference-profile initial-temperature \
  --surface-temperature 273.15 --mantle-temperature 1273.15 \
  --lithosphere-thickness 100e3 --minimum-temperature 273.15
```

The converter copies the `26 x 180 x 91` LLNL grid and follows the cited 28-layer EGM08 case exactly:

`T_obs = max(273 K, T_ad(depth) + w(depth) * delta(ln Vs) * [dT/dlnVs](depth))`,

where `w` is the 300 km / 20 km logistic transition and the scaling profile is endpoint-clamped. The output has `r phi theta temperature` columns and can be materialized once into the terminal temperature FE space. The forward model therefore remains thermal-only.

The current forward model uses fixed thermal endpoints of 273.15 K at the surface and 2273.15 K at the CMB. The command above instead uses the forward initial-temperature profile as the tomography background: it rises linearly from 273.15 to 1273.15 K over the uppermost 100 km and is 1273.15 K below. It then adds the unscaled Steinberger `delta(ln Vs) * dT/dlnVs` anomaly through the same 300 km / 20 km logistic transition. It writes a new file and never overwrites the original `tomography_temperature_observation.txt`, which remains an unscaled Steinberger diagnostic.

## Qualification sequence

`zahirovic2015_td_temperature_pilot.prm` runs two accepted transitions at global refinement 2 with `stokes cached` and dense trajectory records. It is intentionally a correctness configuration, not a production configuration.

The companion `zahirovic2015_td_gplates_recovery_diagnostic.prm` currently fails as expected: rebuilding Stokes from archived temperature produces a relative velocity difference of `5.8e-2` at record zero. This demonstrates that `minimal` trajectory storage is not yet safe with GPlates forcing. Phase-A primal replay also explicitly rejects boundary-velocity plugins. Use cached trajectory storage until the GPlates recovery/replay state is audited and corrected.

Advance only after it succeeds:

1. Complete the cached pilot and compare its terminal objective and gradient over MPI ranks.
2. Run `zahirovic2015_td_temperature_r3_capacity.prm` on 96 ranks. It changes only global refinement (r=2 -> r=3); retain two accepted transitions first, then 10 transitions, then the 10 Ma qualification.
3. Use `safe incremental` cleanup once restart behavior is tested with cached states.
4. Do not select `minimal` or sparse replay until the GPlates recovery/replay diagnostic is made reproducible and has a dedicated regression test.

`zahirovic2015_td_temperature_r3_10ma_lbfgs_bounds_192.prm` is the first
full-duration, fixed-r=3 optimization qualification. It runs one bounded ROL
L-BFGS update from 10 Ma to present day, with 273.15--2273.15 K bounds on the
physical initial temperature and ordinary visualization disabled. Its initial
trust-region radius is in the physical-temperature L2 metric; do not copy the
unit-scale default from the nondimensional synthetic benchmarks.

`slurm/run_zahirovic2015_td_temperature_r3_capacity_96.slurm` is the corresponding one-node capacity job. Record active cells, DoFs, forward/reverse wall time, `VmPeak`, Stokes iterations, archive bytes, and per-rank filesystem bandwidth before choosing r=4 or a longer trajectory. It refuses to reuse an existing run directory.

On the current `cpu-clx:test` filesystem, growing an existing shared MPI trajectory segment stalled in `MPI_File_set_size()` at the second forward state on 96 ranks. `zahirovic2015_td_temperature_r3_segment1_capacity.prm` and its `..._segment1_capacity_96.slurm` launcher are the workaround: one record per segment prevents that extension, at the cost of one trajectory file per accepted state. This changes only storage layout, not the forward or adjoint discretization.

The next temporal scaling input is `zahirovic2015_td_temperature_r3_step10_segment1.prm`. It extends only the accepted-step count to ten and suppresses intermediate visualization output, so its wall time and trajectory-byte growth isolate the cost of the forward/reverse recurrence.

The archive writer no longer calls `MPI_File_set_size()` before a collective explicit-offset write: the write itself extends a regular file, and `MPI_File_sync()` plus manifest publication preserve the original payload-before-metadata commit order. `zahirovic2015_td_temperature_r3_step5_iofix.prm` is the 96-rank regression case; it reaches six archived states, including the fifth payload write where the old backend stalled.

The original adaptive mesh had local refinement through level 5. A fixed `r=5` mesh is not an equivalent substitute: it is globally finer and should not be the first scale target. The pilot starts at `r=2`; the first physically useful fixed-mesh comparison should be chosen from measured `r=3` and `r=4` capacity runs.

## Explicit modelling choices

- The layer boundaries and five depth viscosities are preserved, but `depth dependent/simple` replaces `depth dependent/latent heat`.
- The simple material model's thermal-prefactor bounds replace the original global latent-heat viscosity bounds. Record the observed min/max viscosity before treating a higher-resolution result as physically comparable.
- Constant radiogenic heating is disabled because its temperature derivative is not in the current reverse operator.
- GPlates forcing must remain tangential at the outer boundary. No normal flow, AMR, material averaging, heating, or extra geoid/topography postprocessing is permitted during this temperature-adjoint qualification path.

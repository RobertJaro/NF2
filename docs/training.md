# Training

Training behavior is controlled by the `training`, `losses`, `loss_scaling`, `data.sampler`, and `data.validation` sections of the YAML config. The bundled templates, such as `nf2/cartesian/sharp_cea.yaml`, are the best starting point for complete files.

```{toctree}
:maxdepth: 1
:caption: Training Details

configuration
```

## Loss Setup

Losses are listed under `losses`. Every explicit loss needs a `type`, a stable `name`, a `weight`, and usually one or more dataset ids.

```yaml
losses:
  - type: boundary
    name: boundary
    weight: 1.0
    datasets: [boundary]
  - type: boundary
    name: potential_boundary
    weight: 1.0
    datasets: potential
```

Use `datasets` to point a loss at boundary, sampler, or validation dataset ids. NF2 v0.4 uses `weight`; the legacy `lambda` key is rejected.

The observational Cartesian templates fit the measured boundary and a potential field on the sides and top, each with weight 1. They apply a scheduled force-free loss in the volume. The direct-B SHARP template also applies a divergence loss on those volume samples. Multi-height LOS/transverse/azimuth configs often use `boundary_los_trv_azi` plus a `height` loss on the elevated boundary. The older `boundary_azi` loss remains available for split transverse/azimuth experiments; prefer `boundary_los_trv_azi` for new ambiguity-aware LOS/transverse/azimuth runs. Spherical configs usually combine `boundary`, `force_free`, `potential`, and sometimes `energy_gradient`.

For `boundary` losses, set `weights` to raw per-component multipliers in dataset component order. For spherical Br/Btheta/Bphi maps, `weights: [1.0, 0.1, 0.1]` keeps Br at full strength and gives Btheta and Bphi one tenth of the Br penalty.

## Loss Schedules

A loss `weight` can be a number or a schedule. Supported schedule types are `exponential`, `linear`, and `step`. If `type` is omitted, NF2 uses an exponential schedule.

```yaml
losses:
  - type: force_free
    name: force_free
    weight:
      type: exponential
      start: 1.0e-5
      end: 1.0e-3
      iterations: 30000
    datasets: [random]
```

The bundled observational Cartesian templates use this ramp. Set its endpoint with `--force_free_weight`. In `sharp_cea_b.yaml` the divergence loss shares the schedule and the height scaling.

## Height Scaling

Loss scaling changes how strongly selected losses contribute across height or radius. The bundled Cartesian vector-potential templates use the following scaling for the force-free loss.

```yaml
loss_scaling:
  - type: b_height
    name: b_height
    loss_ids: [force_free]
    power: 2
    detach: true
```

`b_height` recomputes the field-strength normalizer for each height group on
every batch. By default, backpropagation treats that normalizer as constant.
Set `detach: false` to differentiate through it.

Spherical examples combine height normalization with radial scaling for selected losses.

```yaml
loss_scaling:
  - type: b_height
    name: b_height
    detach: true
    power: 2
    loss_ids: [force_free, potential_top, energy_gradient]
  - type: radial
    name: radial
    base_radius: 1.03
    max_radius: 1.3
    loss_ids: [energy_gradient, potential_top]
```

For multi-height data, set `height_mapping` on the elevated boundary and add a matching height transform:

```yaml
data:
  boundaries:
    - id: chromosphere
      type: los_trv_azi
      height_mapping: { z: 2.0, z_min: 0.0, z_max: 20.0 }
transforms:
  - type: height
    height_range: [0, 20]
    datasets: [chromosphere]
```

## Optical-depth layer ordering

For maps at multiple optical depths, set `log_tau` on each boundary and use one
shared `optical_depth` transform for those datasets. To favor greater height at
smaller log τ, add the following loss to the magnetic boundary and physics losses:

```yaml
transforms:
  - type: optical_depth
    datasets: [visp_deep, visp_upper]
    max_height: 2.0  # Mm
losses:
  - type: optical_depth_ordering
    name: layer_order
    datasets: [visp_deep, visp_upper]
    weight: 1.0
```

At each sampled location, NF2 differentiates the mapped height with respect to
log τ at fixed x and y. The loss is the batch mean of
`max(0, ∂z/∂log τ)²`, with height in Mm and log τ in dex. The weight sets the
strength of this soft constraint. Decreasing and flat slopes both contribute
zero, so the absolute heights and layer spacing remain free. The penalty is
evaluated locally at sampled depths; ordering between samples is not guaranteed.

### Validate an optical-depth cube

For a ViSP boundary, reuse its field files in a validation dataset and give
both dataset IDs to the same height transform. The example assumes the training
boundary has `id: visp` and YAML anchor `&visp`.

```yaml
data:
  validation:
    - <<: *visp
      id: visp_validation
      log_tau_layers: [-0.5, -2, -4, -6]
      reference_height: /path/to/z_Mm_fullres.npy
transforms:
  - {type: optical_depth, max_height: 2.0, datasets: [visp, visp_validation]}
callbacks:
  - {type: optical_depth, dataset: visp_validation}
```

Choose depths present in the input cube. W&B shows the learned height in XY
at each selected depth on a shared Mm scale. Providing a co-aligned height
cube adds a supplied-height column for comparison. Each depth also has a
figure comparing fitted and observed Bp, Bt and Br in gauss. NF2 evaluates the
field at the learned height of each observed pixel. Pixels with missing
reference heights still contribute to the field comparison.

## Batch Sizes

The packaged observational Cartesian configs use 2048 samples shared across the observed boundaries and 4096 random volume samples per training batch. The generated potential boundary uses one quarter of `data.batch_size` by default (512 samples here). To reduce training memory, lower the observed-boundary or sampler batch size.

```yaml
data:
  batch_size: 2048
  sampler:
    type: height
    batch_size: 4096
```

For spherical `random_radial_grouped` samplers, `batch_size` must be divisible by `n_lat_lon_sample`.

```yaml
data:
  samplers:
    - id: random
      type: random_radial_grouped
      batch_size: 8192
      n_lat_lon_sample: 64
```

Validation can use a smaller `batch_size` than training. This is useful when callbacks or metrics run out of memory even though training batches fit.

## Loader And Series Cadence

NF2 defaults to 4 PyTorch DataLoader workers. On shared filesystems or series runs with frequent DataLoader reloads, lowering validation workers often reduces transition overhead:

```yaml
data:
  num_workers: 4
  validation_num_workers: 0
  prefetch_factor: 2
```

Single and series runs reuse `work_path/data_module.pkl` when it already exists. Pass
`--reload` to the extrapolation command after changing the input data configuration
or when the saved data module must be rebuilt.

For series runs, `data.num_workers` also controls the multiprocessing pool used to preload per-step data modules. Set `data.data_module_workers` only when that preload pool should differ from the PyTorch DataLoader worker count.

Series configs advance to a new dataset every epoch by default. The example series configs validate every 10th dataset while still saving one `.nf2` result per dataset:

```yaml
training:
  reload_dataloaders_every_n_epochs: 1
  check_val_every_n_epoch: 10
```

If preloading every series step uses too much memory, set `data.preload_data_modules: false` to load only the active step.

## Validation Resolution

Large active regions can make Cartesian validation cubes expensive. Reduce validation resolution by increasing `ds_per_pixel` on `cube` or `slices`, or by lowering the global validation density.

```yaml
data:
  validation_pixel_per_ds: 64
  validation:
    - id: cube
      type: cube
      ds_per_pixel: 0.03125
      batch_size: 4096
    - id: slices
      type: slices
      n_slices: 6
      batch_size: 4096
```

For spherical validation, reduce `sphere.resolution`, `spherical_slices.longitude_resolution`, or `spherical_slices.n_slices`.

```yaml
data:
  validation:
    - id: sphere
      type: sphere
      resolution: 128
      batch_size: 1024
    - id: slices
      type: spherical_slices
      longitude_resolution: 128
      n_slices: 5
```

## Out Of Memory Errors

When training fails with CUDA out-of-memory errors, reduce memory in this order:

1. Lower `data.sampler.batch_size` or spherical sampler `batch_size`.
2. Lower boundary dataset `batch_size`, especially high-resolution full-disk maps.
3. Reduce validation `batch_size` and validation resolution.
4. Increase `potential_boundary.strides` for Cartesian runs.
5. Reduce `model.network.hidden_dim` only after data and validation batches have been tuned.

If the error happens only during export or `nf2 metrics`, pass a smaller evaluation batch size to the command:

```bash
nf2 metrics ./runs/case/extrapolation_result.nf2 --batch_size 2048 --Mm_per_pixel 0.72 --height_range 0 80
```

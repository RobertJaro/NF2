# Full YAML Reference

This page is generated from `nf2.reference` and mirrors the public v0.4 YAML schema.

## General Run Keys

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| path | str | ./runs/nf2 | Directory for checkpoints, logs, and extrapolation_result.nf2. |
| work_path | str \| null | path/work | Optional scratch directory for preprocessed arrays. |
| logging | dict | {} | Options passed to the Lightning/W&B logger. |
| logging.project | str | logger default | W&B project name when W&B logging is enabled. |
| logging.name | str | logger default | Run name shown in W&B/log output. |
| meta_path | str | none | Optional previous NF2 or Lightning checkpoint used as the training start state. |

## Data And Geometry

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| data.geometry | cartesian \| spherical | required | Extrapolation geometry. |
| data.normalization.Mm_per_ds | float | 100 | Length represented by one model coordinate unit. |
| data.normalization.Gauss_per_dB | float | 1000 | Magnetic-field strength represented by one model field unit. |
| data.boundaries | list[dict] | required | Boundary observations, analytical fields, or maps. |
| data.boundaries[].id | str | boundary / generated | Stable dataset id used by losses, transforms, callbacks, and series references. |
| data.boundaries[].type | str | required | Dataset implementation name. See the dataset reference for supported types. |
| data.boundaries[].files | dict \| list[dict] \| glob | dataset dependent | Input file mapping or series file mapping for observational datasets. |
| data.boundaries[].errors | dict \| list[dict] | optional | Optional uncertainty-file mapping. Bundled templates skip unresolved error placeholders. |
| data.boundaries[].batch_size | int | data batch size | Per-dataset batch size override. |
| data.boundaries[].requires_jacobian | bool | dataset dependent | Whether this dataset must provide derivatives for losses or callbacks. |
| data.boundaries[].Mm_per_pixel | float | dataset default | Spatial sampling for this boundary in Mm per pixel. |
| data.boundaries[].coordinate_center | list[float] \| dict | [0, 0] | Cartesian coordinate assigned to the boundary center, in Mm. |
| data.boundaries[].log_tau | float | none | Log optical depth of a Cartesian map, used as the third input coordinate for an optical_depth transform. |
| data.boundaries[].height_mapping | dict | none | Height metadata for multi-height Cartesian boundary datasets. |
| data.boundaries[].mask_configs | dict \| list[dict] | none | Spherical map masking/filtering configuration. |
| data.boundaries[].mask_configs.type | str | mask dependent | Mask/filter implementation name, for example `mu_filter` or `reference`. |
| data.boundaries[].mask_configs.min | float | mask dependent | Minimum value for simple threshold-style masks such as `mu_filter`. |
| data.boundaries[].mask_configs.file | str | required for reference masks | Reference map file used by spherical `reference` masks. |
| data.boundaries[].mask_configs.mu_filter | dict | optional | Nested mu-angle filter applied inside a spherical `reference` mask. |
| data.boundaries[].mask_configs.mu_filter.min | float | mask dependent | Minimum mu value for the nested reference-mask filter. |
| data.boundaries[].mask_configs[].type | str | mask dependent | Mask/filter implementation name when masks are provided as a list. |
| data.boundaries[].mask_configs[].min | float | mask dependent | Minimum value when list-form masks use `mu_filter`. |
| data.validation | list[dict] | geometry default | Validation grids and plotting datasets. |
| data.validation[].id | str | generated | Stable validation dataset id used by callbacks. |
| data.validation[].type | str | required | Validation dataset implementation name. |
| data.validation[].files | dict \| list[dict] \| glob | dataset dependent | Input file mapping for validation datasets. |
| data.validation[].errors | dict \| list[dict] | optional | Optional validation uncertainty-file mapping. |
| data.validation[].filter_nans | bool | dataset default | Whether to filter NaN samples in spherical map validation datasets. |
| data.validation[].shuffle | bool | dataset default | Whether to shuffle validation samples. |
| data.validation[].plot_overview | bool | dataset default | Whether to prepare overview plots for spherical map validation datasets. |
| data.validation[].plot_currents | bool | dataset default | Whether spherical slice validation plots include current-density views. |
| data.validation[].n_slices | int | dataset default | Number of slices for slice-based validation datasets. |
| data.validation[].mask_configs.type | str | mask dependent | Mask/filter implementation name for validation map datasets. |
| data.validation[].mask_configs.min | float | mask dependent | Minimum value for validation threshold-style masks such as `mu_filter`. |
| data.validation[].mask_configs[].type | str | mask dependent | Mask/filter implementation name when validation masks are provided as a list. |
| data.validation[].mask_configs[].min | float | mask dependent | Minimum value when list-form validation masks use `mu_filter`. |
| data.batch_size | int | 4096 spherical, 8192 cartesian | Loader fallback. Packaged observational Cartesian templates set 2048 total observed-boundary samples per batch. |
| data.validation_batch_size | int | 16384 | Cartesian validation batch size. |
| data.validation_pixel_per_ds | float | 128 | Cartesian validation sampling density; larger values make coarser validation cubes. |
| data.sampler | dict | height sampler | Cartesian physics sampling dataset. |
| data.sampler.type | height \| default | height | Cartesian random sampler type. |
| data.sampler.batch_size | int | 4096 in observational templates | Cartesian random sampler batch size. |
| data.samplers | list[dict] | random_radial_grouped | Spherical physics sampling datasets. |
| data.samplers[].id | str | source_surface for random_source_surface_boundary, otherwise random | Spherical sampler ID used by losses. Training boundaries and samplers must have distinct IDs. |
| data.samplers[].type | random_radial_grouped \| random_spherical \| random_fixed_radius \| random_source_surface_volume \| random_source_surface_boundary | random_radial_grouped | Spherical random sampler type. |
| data.samplers[].batch_size | int | data.batch_size | Spherical random sampler batch size. |
| data.samplers[].reference_map | str \| dict | optional | FITS map used to derive Carrington latitude/longitude sampling bounds. |
| data.samplers[].reference_map.file | str | required for dict form | FITS file whose finite pixels define the angular sampling bounds. |
| data.samplers[].reference_map.mu_filter | float \| dict | optional | Restrict bound extraction by the map's heliocentric mu value. |
| data.potential_boundary | dict | FFT potential | Cartesian potential boundary data. Use type: none to disable. |
| data.potential_boundary.id | str | ignored | Accepted for readability; normalized away because the runtime id is `potential`. |
| data.potential_boundary.type | potential \| potential_top \| none | potential | Potential side/top boundary mode. |
| data.potential_boundary.strides | int | 4 | Downsample factor for potential boundary generation. |
| data.z_range | list[float] | loader default | Cartesian height range in Mm where supported by the loader. |
| data.max_radius | float | loader default | Spherical outer radius in solar radii where supported by the loader. |
| data.iterations | int | 10000 | Number of random sampler batches per epoch-like pass. |
| data.num_workers | int | 4 | Default PyTorch DataLoader workers for training and validation loaders. Series preloading uses this value unless data.data_module_workers is set. |
| data.train_num_workers | int | data.num_workers | PyTorch DataLoader workers for training loaders. |
| data.validation_num_workers | int | data.num_workers | PyTorch DataLoader workers for validation loaders. |
| data.prefetch_factor | int | 5 | Training DataLoader prefetch factor when workers are enabled. |
| data.persistent_workers | bool | true | Keep training DataLoader workers alive while a loader is active. |
| data.preload_data_modules | bool | true | For series runs, preload all step data modules up front instead of loading each step lazily. |
| data.data_module_workers | int | data.num_workers | Series-only multiprocessing workers used to preload per-step data modules. |

## Model

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| model.field | vector_potential \| open_vector_potential \| open_scaled_vector_potential \| scaled_vector_potential \| free_boundary_vector_potential \| source_surface_vector_potential \| fixed_source_surface_vector_potential \| b | vector_potential | Field representation. |
| model.network.type | siren | siren | Only SIREN networks are supported. |
| model.network.hidden_dim | int | 256 cartesian, 512 spherical | SIREN hidden width. |
| model.network.layers | int | model default | Number of SIREN layers. |
| model.network.w0 | float | model default | SIREN frequency scale for hidden layers. |
| model.network.w0_initial | float | model default | SIREN frequency scale for the first layer. |
| model.radial_power | float | 2.0 | Radial power applied to the scaled vector potential as `(r / R_sun)^-radial_power`. |
| model.coordinate_radial_power | float | 4.0 | Radial power for compressing SIREN input coordinates in scaled models, applied as `coords * (r / R_sun)^-coordinate_radial_power`. |
| model.base_radius | float | R_sun in model units | Reference radius for `scaled_vector_potential`; omit for spherical runs. |
| model.source_surface.height_range | list[float] | [2.0, 2.5] | Allowed learned source-surface radius range in solar radii. |
| model.source_surface.initial_radius | float | midpoint of height_range | Initial spherical radius for free_boundary_vector_potential; strictly inside height_range. |
| model.source_surface.height | float | 2.0 | Fixed source-surface radius in solar radii for fixed_source_surface_vector_potential. |
| model.source_surface.hidden_dim | int | 64 | Hidden width of the source-surface height SIREN. |
| model.source_surface.layers | int | 3 | Number of source-surface height SIREN layers. |
| model.source_surface.w0 | float | 1.0 | Source-surface height hidden-layer frequency scale. |
| model.source_surface.w0_initial | float | 1.0 | Source-surface height first-layer frequency scale. |
| model.source_surface.transition_width | float | 0.1 | Radial scale length of the sigmoid interior-potential gate in solar radii. |
| model.open_field.hidden_dim | int | 64 | Hidden width of the tangential angular open-potential SIREN. |
| model.open_field.layers | int | 3 | Number of tangential angular open-potential SIREN layers. |

## Training

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| training.validation_radial_extension | bool | true | Evaluate the free-boundary exterior as a radial inverse-square continuation during validation; training stays raw. |
| training.epochs | int | 15 | Number of Lightning epochs. |
| training.optimizer.type | adam \| soap | adam | Optimizer implementation. SOAP uses zero weight decay. |
| training.optimizer.start | float | 5e-4 | Initial learning rate. |
| training.optimizer.end | float | 5e-5 | Final learning rate. |
| training.optimizer.iterations | int | 100000 | Learning-rate schedule length. |
| training.optimizer.* | any | optimizer default | Additional optimizer-specific keyword argument. Weight decay is fixed at zero. |
| training.gradient_clip_val | float | 0.1 | Gradient clipping value passed to the Lightning Trainer unless overridden in training.trainer. |
| training.matmul_precision | str | medium | Torch matmul precision setting used before training. |
| training.reload_dataloaders_every_n_epochs | int | 1 for series | Series cadence for advancing to the next dataset. |
| training.check_val_every_n_epoch | int | 1 | Lightning validation cadence. Series examples use 10 to validate every 10th dataset. |
| training.val_check_interval | int \| float | Lightning default | Optional Lightning validation interval alias used by single-run training. |
| training.trainer | dict | {} | Additional Lightning Trainer keyword arguments. |
| training.trainer.* | any | Lightning default | Additional keyword passed through to `lightning.pytorch.Trainer`. |

## Losses And Scaling

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| losses[].target_radius | float | 2.2 | Expected solid-angle mean radius in solar radii for source_surface_mean. |
| losses[].radius_scale | float | 0.2 | Mean-radius deviation scale in solar radii for the quartic source_surface_mean prior. |
| losses | list[dict] | geometry default | Training objective terms. Omit to use geometry-specific defaults. |
| losses[].type | str | geometry default | Loss implementation name. Supported values are boundary, boundary_br, boundary_los_trv, boundary_azi, boundary_los_trv_azi, boundary_los, divergence, force_free, potential, weighted_height, height, optical_depth_ordering, NaNs, radial, source_surface_height, source_surface_mean, source_surface_transition_radial, min_height, energy_gradient, energy, sigma_j. |
| losses[].name | str | type | Stable logging and scaling identifier. |
| losses[].weight | float \| schedule | required when explicit | Loss weight. The legacy lambda key is not accepted. |
| losses[].weight.type | exponential \| linear \| step | exponential | Schedule type when `weight` is a mapping. |
| losses[].weight.start | float | required for exponential/linear | Initial scheduled loss weight. |
| losses[].weight.end | float | required for scheduled weights | Final scheduled loss weight. |
| losses[].weight.iterations | int | required for exponential/linear | Number of optimizer steps over which to change the weight. |
| losses[].weight.steps | int | required for step | Step interval for step schedules. |
| losses[].datasets | str \| list[str] | loss default | Dataset ids used by the loss. |
| losses[].weights | list[float] | [1.0, 1.0, 1.0] for boundary | Raw per-component multipliers for `boundary` losses, ordered like the dataset field components. |
| losses[].ambiguous | bool | loss default | For boundary, allow a joint sign flip of the first two components in the comparison frame and preserve the signed third component. For boundary_los_trv_azi, allow either transverse azimuth. |
| losses[].disambiguate | bool | true for boundary_azi | Use a pi-periodic azimuth loss for legacy `boundary_azi` so 180-degree ambiguous directions are equivalent. |
| loss_scaling | list[dict] | geometry default | Spatial scaling modules for selected losses. |
| loss_scaling[].type | exponential \| potential_fit \| b_height \| radial | geometry default | Loss-scaling module type. |
| loss_scaling[].name | str | type | Stable loss-scaling module name. |
| loss_scaling[].loss_ids | list[str] | required | Loss names to scale. |
| loss_scaling[].base_radius | float | 1.1 radial default | Solar-radius baseline for radial scaling. |
| loss_scaling[].max_radius | float \| null | none | Optional outer radius used to normalize radial scaling. |
| loss_scaling[].power | float | module default | Exponent used by b_height or potential_fit scaling. |
| loss_scaling[].detach | bool | true | Detach the b_height field-strength normalizer during backpropagation. Set false to differentiate through it. |

## Callbacks And Transforms

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| callbacks | list[dict] | geometry default | Validation plots and metrics logged during training. |
| callbacks[].type | boundary \| optical_depth \| metrics \| slices \| spherical_slices \| source_surface \| fits_comparison \| disambiguation \| los_trv_azi_boundary | required | Callback implementation name. |
| callbacks[].dataset | str | required for most callbacks | Public alias for validation dataset id; normalized internally to `ds_id`. |
| callbacks[].name | str | callback default | Optional display/logging name for callbacks that support it. |
| callbacks[].plot | bool | true | For plotting callbacks, set false to keep scalar metrics but skip image rendering/logging. |
| callbacks[].component_labels | list[str] | callback default | Optional labels for vector-component plots. |
| transforms | list[dict] | [] | Optional coordinate/field transforms applied to datasets. |
| transforms[].type | height_range \| height \| optical_depth \| azimuth | required | Transform implementation name. |
| transforms[].datasets | str \| list[str] | required | Dataset ids to transform; normalized internally to `ds_id`. |
| transforms[].w0_initial | float | 5.0 | First-layer SIREN frequency for height and optical_depth mappings. |
| transforms[].height_range | list[float] | required for height | Height range in Mm for learned height transforms. |
| transforms[].max_height | float | required for optical_depth | Maximum optical-depth transform height in Mm. |
| transforms[].max_log_optical_depth | float | -5 | Maximum log optical depth for optical-depth transforms. |

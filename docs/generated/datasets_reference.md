# Dataset And Sampler Reference

Dataset entries are used under `data.boundaries`, `data.validation`, `data.sampler`, and `data.samplers`.

## Dataset Types

| Type | Role | Description |
| --- | --- | --- |
| analytical | benchmark boundary | Low & Lou analytical fields for case1/case2 benchmarks. |
| sharp | cartesian boundary | SHARP CEA Br/Bt/Bp FITS input, optionally with uncertainty maps. |
| fits | cartesian boundary | Generic Cartesian Br/Bt/Bp FITS files. |
| los_trv_azi | cartesian boundary | LOS/transverse/azimuth FITS input with automatic disambiguation support. |
| los | cartesian boundary | Line-of-sight-only Cartesian boundary input. |
| fld_inc_azi | cartesian boundary | Field strength/inclination/azimuth FITS input. |
| optical_depth_cube | cartesian boundary | Co-spatial Br, Bt, Bp NumPy cubes with physical x/y maps and a log optical-depth axis. |
| numpy | cartesian boundary | Preprocessed NumPy Cartesian vector-field input. |
| muram_slice | cartesian boundary | MURaM slice boundary input. |
| muram_cube | cartesian boundary | MURaM cube boundary input. |
| height | cartesian sampler | Random Cartesian volume samples for physics losses such as force-free and divergence. |
| potential | cartesian boundary | Potential-field boundary generated from the photospheric boundary. |
| map | spherical boundary | Spherical Br/Bt/Bp map input for full-disk or synoptic maps. |
| random_radial_grouped | spherical sampler | Grouped radial samples in the spherical volume. |
| random_spherical | spherical sampler | Ungrouped random samples in the spherical volume. |
| random_fixed_radius | spherical sampler | Area-uniform random samples on one spherical radial shell. |
| random_source_surface_volume | spherical sampler | Uniform fractional-radius samples below learned Rss; mapped on device. |
| random_source_surface_boundary | spherical sampler | Uniform solid-angle samples mapped to the learned Rss boundary. |
| fits_reference | spherical validation | Reference spherical FITS comparison dataset. |
| sphere | spherical validation | Spherical validation grid for field-quality callbacks. |
| spherical_slices | spherical validation | Radial or angular slices for spherical visualization callbacks. |

## `optical_depth_cube`

Role: cartesian boundary.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| files.Br, files.Bt, files.Bp | paths | required | Three .npy field components in gauss, ordered (row, column, depth). NF2 uses (Bp, -Bt, Br). |
| files.x, files.y | paths | required | Two .npy coordinate maps in Mm relative to the model origin, ordered (row, column). |
| files.log_tau | path | required | One-dimensional .npy log optical-depth axis shared by all pixels. Apply an optical_depth transform to this dataset. |
| log_tau_layers | list[float] | all planes | For validation, select distinct sampled log optical depths and retain XY pixel positions for the optical_depth callback. |
| reference_height | path | optional | Geometrical heights in Mm as a .npy cube matching the field arrays. Use with log_tau_layers for validation comparisons. |

## `random_source_surface_volume`

Role: spherical sampler.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| batch_size | int | data.batch_size | Samples per batch, divisible by n_lat_lon_sample. |
| n_lat_lon_sample | int | 128 | Number of directions per shared fractional height. |
| radial_sampling_exponent | float | 1 | Exponent of uniform u in r=1+u*(Rss-1); 1 gives uniform radial fractions. |
| latitude_range | list[float] | [-90, 90] | Angular limits in degrees unless unit is changed. |
| longitude_range | list[float] | [0, 360] | Angular limits in degrees unless unit is changed. |
| reference_map | str \| dict | optional | Derive angular bounds from finite map pixels. |
| length | int \| null | data.iterations | Number of batches per epoch. |
| requires_jacobian | bool | true | Enable field derivatives for interior physics losses. |

## `random_source_surface_boundary`

Role: spherical sampler.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| batch_size | int | data.batch_size | Learned boundary samples per batch. |
| latitude_range | list[float] | [-90, 90] | Angular limits in degrees unless unit is changed. |
| longitude_range | list[float] | [0, 360] | Angular limits in degrees unless unit is changed. |
| length | int \| null | data.iterations | Number of batches per epoch. |
| requires_jacobian | bool | false | Radiality uses B; curl(A) and surface gradients remain enabled. |

## `analytical`

Role: benchmark boundary.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| case | int \| str | 1 | Analytical Low & Lou case identifier. |
| boundary | full \| bottom | full | Use the full analytical volume as a boundary dataset or only the lower boundary for validation. |
| bounds | list[float] | loader default | Physical Cartesian volume bounds for the benchmark field. |
| resolution | int \| list[int] | loader default | Sampling resolution used to generate the benchmark boundary. |
| batch_size | int | shared boundary batch size | Boundary samples per training batch. |

## `sharp`

Role: cartesian boundary or validation.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| files.Br | str | required | Radial magnetic-field FITS file. |
| files.Bt | str | required | Theta/transverse magnetic-field FITS file. |
| files.Bp | str | required | Phi/azimuthal magnetic-field FITS file. |
| errors.Br_err | str | optional | Radial uncertainty FITS file. |
| errors.Bt_err | str | optional | Theta/transverse uncertainty FITS file. |
| errors.Bp_err | str | optional | Phi/azimuthal uncertainty FITS file. |
| Mm_per_pixel | float | FITS/WCS default | Boundary plate scale in Mm per pixel. |
| coordinate_center | list[float] \| dict | [0, 0] | Cartesian coordinate of the image center in Mm. |
| slice | slice \| null | null | Optional image subset. |
| batch_size | int | shared boundary batch size | Boundary samples per training or validation batch. |

## `fits`

Role: cartesian boundary or validation.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| files.Br | str | required | Radial/vertical magnetic-field FITS file. |
| files.Bt | str | required | Transverse x/theta component FITS file. |
| files.Bp | str | required | Transverse y/phi component FITS file. |
| errors.Br_err | str | optional | Vertical-component uncertainty FITS file. |
| errors.Bt_err | str | optional | Transverse x/theta uncertainty FITS file. |
| errors.Bp_err | str | optional | Transverse y/phi uncertainty FITS file. |
| load_map | bool | dataset default | Load FITS as SunPy maps when coordinate metadata are needed. |
| Mm_per_pixel | float | dataset default | Boundary plate scale in Mm per pixel. |
| coordinate_center | list[float] \| dict | [0, 0] | Cartesian coordinate of the image center in Mm. |
| batch_size | int | shared boundary batch size | Boundary samples per training or validation batch. |

## `los_trv_azi`

Role: cartesian boundary or validation.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| files.B_los | str | required | Line-of-sight magnetic-field FITS file. |
| files.B_trv | str | required | Transverse-field magnitude FITS file. |
| files.B_azi | str | required | Azimuth FITS file. |
| ambiguous_azimuth | bool | false | Train/evaluate both azimuth disambiguation branches when supported by the loss. |
| load_map | bool | dataset default | Load map metadata for coordinate conversion and plotting. |
| height_mapping | dict | none | Map this boundary to a height or learned height range, for multi-height runs. |
| Mm_per_pixel | float | dataset default | Boundary plate scale in Mm per pixel. |
| coordinate_center | list[float] \| dict | [0, 0] | Cartesian coordinate of the image center in Mm. |
| batch_size | int | shared boundary batch size | Boundary samples per training or validation batch. |

## `los`

Role: cartesian boundary or validation.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| files.B_los | str | required | Line-of-sight magnetic-field FITS file. |
| Mm_per_pixel | float | dataset default | Boundary plate scale in Mm per pixel. |
| coordinate_center | list[float] \| dict | [0, 0] | Cartesian coordinate of the image center in Mm. |
| batch_size | int | shared boundary batch size | Boundary samples per training or validation batch. |

## `fld_inc_azi`

Role: cartesian boundary or validation.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| files.B_fld | str | required | Field-strength FITS file. |
| files.B_inc | str | required | Inclination FITS file. |
| files.B_azi | str | required | Azimuth FITS file. |
| Mm_per_pixel | float | dataset default | Boundary plate scale in Mm per pixel. |
| coordinate_center | list[float] \| dict | [0, 0] | Cartesian coordinate of the image center in Mm. |
| batch_size | int | shared boundary batch size | Boundary samples per training or validation batch. |

## `height`

Role: cartesian sampler.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| batch_size | int | 4096 in observational templates | Random volume samples per training batch. |
| type | height \| default | height | Height-biased sampler or uniform Cartesian sampler. |
| z_sample | int | 128 | Number of heights sampled per xy location. |
| z_sampling_exponent | float | 2 | Bias random samples toward lower heights when greater than 1. |
| length | int \| null | data.iterations | Number of sampler batches per epoch-like pass. |
| requires_jacobian | bool | true | Required for force-free, divergence, and potential losses. |

## `potential`

Role: cartesian potential boundary.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| type | potential \| potential_top \| none | potential | Potential-field side/top boundary mode. |
| strides | int | 4 | Downsample factor for generating the potential boundary. |
| method | fft \| direct | fft | Potential-field solver. |
| batch_size | int | boundary batch size / 4 | Potential boundary samples per batch. |
| requires_jacobian | bool | false | Usually disabled for boundary matching. |

## `cube`

Role: cartesian validation.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| ds_per_pixel | float | 1 / validation_pixel_per_ds | Validation grid spacing in model units. |
| batch_size | int | validation_batch_size | Validation samples per batch. |
| requires_jacobian | bool | true | Needed for quality metrics that use derivatives. |

## `slices`

Role: cartesian validation.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| n_slices | int | 10 | Number of height slices to evaluate and plot. |
| batch_size | int | 4096 | Validation samples per batch. |
| requires_jacobian | bool | true | Needed for current-density plots. |

## `map`

Role: spherical boundary or validation.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| files.Br | str | required | Radial magnetic-field map. |
| files.Bt | str | required | Theta magnetic-field map. |
| files.Bp | str | required | Phi magnetic-field map. |
| errors.Br_err | str | optional | Radial uncertainty map, merged into the file map internally. |
| errors.Bt_err | str | optional | Theta uncertainty map, merged into the file map internally. |
| errors.Bp_err | str | optional | Phi uncertainty map, merged into the file map internally. |
| mask_configs | dict | optional | Optional masking/filtering, for example a `mu_filter`. |
| filter_nans | bool | dataset default | Whether to filter NaN samples. |
| shuffle | bool | dataset default | Whether to shuffle map samples. |
| plot_overview | bool | dataset default | Whether to prepare overview plots. |
| batch_size | int | data.batch_size or dataset default | Map samples per batch. |
| requires_jacobian | bool | false for boundary examples | Enable only when the dataset feeds derivative-based losses. |

## `random_radial_grouped`

Role: spherical sampler.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| batch_size | int | 16384 in examples | Random spherical volume samples per batch. |
| n_lat_lon_sample | int | 128 | Number of angular samples; `batch_size` must be divisible by this value. |
| radial_sampling_exponent | float | 1 | Bias radial samples when greater than 1. |
| reference_map | str \| dict | optional | FITS map used to derive Carrington angular bounds; dict form accepts `file` and optional `mu_filter`. |
| latitude_range | list[float] | [-90, 90] | Latitude range in degrees unless `unit` is changed. |
| longitude_range | list[float] | [0, 360] | Longitude range in degrees unless `unit` is changed. |
| length | int \| null | data.iterations | Internal sampler length; public YAML should usually use data.iterations. |
| requires_jacobian | bool | true | Required for force-free, potential, and energy-gradient losses. |

## `random_spherical`

Role: spherical sampler.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| batch_size | int | data.batch_size | Random spherical volume samples per batch. |
| reference_map | str \| dict | optional | FITS map used to derive Carrington angular bounds; dict form accepts `file` and optional `mu_filter`. |
| latitude_range | list[float] | [-90, 90] | Latitude range in degrees unless `unit` is changed. |
| longitude_range | list[float] | [0, 360] | Longitude range in degrees unless `unit` is changed. |
| length | int \| null | data.iterations | Internal sampler length; public YAML should usually use data.iterations. |
| requires_jacobian | bool | true | Required for force-free, potential, and energy-gradient losses. |

## `random_fixed_radius`

Role: spherical sampler.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| batch_size | int | data.batch_size | Random fixed-radius surface samples per batch. |
| radius | float \| null | data.max_radius | Sampling radius in solar radii; omit to sample the top boundary. |
| latitude_range | list[float] | [-90, 90] | Latitude range in degrees unless `unit` is changed. |
| longitude_range | list[float] | [0, 360] | Longitude range in degrees unless `unit` is changed. |
| length | int \| null | data.iterations | Internal sampler length; public YAML should usually use data.iterations. |
| requires_jacobian | bool | false | Usually disabled because radial-top losses only need the field vector. |

## `sphere`

Role: spherical validation.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| resolution | int | 256 | Radial and longitude resolution of the validation sphere. |
| batch_size | int | 1024 | Validation samples per batch. |
| latitude_range | list[float] | [-90, 90] | Latitude range in degrees unless `unit` is changed. |
| longitude_range | list[float] | [0, 360] | Longitude range in degrees unless `unit` is changed. |
| requires_jacobian | bool | true | Needed for derivative-based quality metrics. |

## `spherical_slices`

Role: spherical validation.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| longitude_resolution | int | 256 | Longitude resolution for slice plots. |
| n_slices | int | 5 | Number of radial slices. |
| plot_currents | bool | false | Include current-density plots in spherical slice callbacks when available. |
| batch_size | int | 1024 | Validation samples per batch. |
| latitude_range | list[float] | [-90, 90] | Latitude range in degrees unless `unit` is changed. |
| longitude_range | list[float] | [0, 360] | Longitude range in degrees unless `unit` is changed. |
| requires_jacobian | bool | true | Needed for current-density plots. |

## `fits_reference`

Role: spherical validation.

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| file | str | required | Reference FITS file. |
| fits_reference_Br | str | template placeholder | Common placeholder used by bundled spherical examples for reference Br files. |
| batch_size | int | data.batch_size | Validation samples per batch. |
| requires_jacobian | bool | false | Usually disabled for reference comparisons. |

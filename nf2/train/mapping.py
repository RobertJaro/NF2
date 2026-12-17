from copy import deepcopy

from nf2.train.callback import OpticalDepthCallback
from nf2.train.callback import SphericalSlicesCallback, SlicesCallback, MetricsCallback, BoundaryCallback, \
    LosTrvAziBoundaryCallback, DisambiguationCallback, SphericalFITSComparisonCallback, SourceSurfaceCallback


def load_callbacks(callback_configs, data_module):
    callbacks = []
    Mm_per_ds = data_module.config['Mm_per_ds']
    Gauss_per_dB = data_module.config['Gauss_per_dB']

    for callback_config in deepcopy(callback_configs):
        callback_type = callback_config.pop('type')
        if callback_type == 'source_surface':
            name = callback_config.pop('name', 'source_surface')
            callbacks.append(SourceSurfaceCallback(name=name, **callback_config))
            continue

        ds_id = callback_config.pop('ds_id')
        if ds_id not in data_module.validation_datasets:
            raise ValueError(
                f'Dataset {ds_id} not found in validation datasets. Check your configuration. '
                f'Available datasets: {list(data_module.validation_datasets.keys())}'
            )
        ds = data_module.validation_datasets[ds_id]

        if callback_type == 'disambiguation':
            callback = DisambiguationCallback(ds_id, ds.cube_shape, Gauss_per_dB, Mm_per_ds, **callback_config)
        elif callback_type == 'spherical_slices':
            callback_config.pop('name', None)
            callback = SphericalSlicesCallback(ds_id, ds.cube_shape, Gauss_per_dB, Mm_per_ds, **callback_config)
        elif callback_type == 'fits_comparison':
            callback_config.pop('name', None)
            callback = SphericalFITSComparisonCallback(ds_id, ds.cube_shape, Gauss_per_dB, Mm_per_ds, **callback_config)
        elif callback_type == 'slices':
            callback_config.pop('name', None)
            callback = SlicesCallback(ds_id, ds.cube_shape, Gauss_per_dB, Mm_per_ds, **callback_config)
        elif callback_type == 'metrics':
            callback = MetricsCallback(ds_id, Gauss_per_dB, Mm_per_ds)
        elif callback_type == 'optical_depth':
            if not hasattr(ds, 'xy_maps'):
                raise ValueError('The optical_depth callback requires an optical_depth_cube with log_tau_layers.')
            callback = OpticalDepthCallback(ds_id, Gauss_per_dB, Mm_per_ds, **callback_config)
        elif callback_type == 'boundary':
            callback = BoundaryCallback(ds_id, ds.cube_shape, Gauss_per_dB, Mm_per_ds, **callback_config)
        elif callback_type == 'los_trv_azi_boundary':
            callback = LosTrvAziBoundaryCallback(ds_id, ds.cube_shape, Gauss_per_dB, Mm_per_ds, **callback_config)
        else:
            raise NotImplementedError(f'Callback type {callback_type} not implemented.')
        callbacks.append(callback)
    return callbacks

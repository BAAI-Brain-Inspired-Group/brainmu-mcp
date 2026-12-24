"""Legacy fMRI pooled statistics."""

FMRI_STATS_ASSET_CONTRACT = 'tokenizer_asset_v10'
POOLED_STATIC = 'pooled_statistics_no_tokenizer'


def static_context_spec():
    return dict(contract='fmri_pooled_static_context_v1', dimension=4,
        features=['mean_global_z', 'log_sigma_relative_median', 'log_abs_tsnr', 'brain_fraction'],
        cell=[8, 8, 8], pooling='brain_voxel_mean_per_cell',
        mean='(mean_volume-global_mean)/max(global_std,1e-6)',
        log_sigma='clip(log(max(std_volume,std_floor)/max(median_brain_std,std_floor)),-3,3)',
        log_tsnr='log(max(abs(mean_volume)/max(std_volume,std_floor),1e-6))',
        brain_fraction='observed_brain_voxels/512',
        mask='frozen_statistics_brain_mask_in_dynamic_volume_placement',
        order='nonempty_cells_row_major_TXYZ_with_T_zero', dtype='float32',
        normalization='identified_record_statistics_only_in_tokenizer_scope',
        prediction='refused_until_condition_only_normalization_is_bound_by_S5',
        ids=False, prequant=False, quantizer=False, reconstruction_loss=False,
        downstream='static_stats_connector_4_to_3584_deferred_to_S5')

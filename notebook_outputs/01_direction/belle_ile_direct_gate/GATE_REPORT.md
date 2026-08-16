# Direct Belle-Ile segmentation gate

Status: **direct_belle_ile_gate_failed**. Next path: `retain_pastis_empirical_primary_and_report_belle_ile_domain_shift`.

This is a frozen zero-shot cross-domain evaluation. The thresholds in the configuration were fixed before inference and were not changed after seeing the outputs. Temporal quality selection used the full raster scene and consulted neither crop classes nor reference parcel geometry.

- Early observation: 2017-04-02 (`data/lane_b_v3/source/sentinel2_l2a_extended/2017-04-02_S2_L2A_extended_cloudmasked.tif`)
- Late observation: 2017-11-13 (`data/lane_b_v3/source/sentinel2_l2a_extended/2017-11-13_S2_L2A_extended_cloudmasked.tif`)
- Common classification support: 1 parcel
- Crop classes with at least ten common matches: 0

## Conditions

| condition | matched_classification_parcels | classification_match_rate | minimum_matches_in_any_fold | object_f1 | boundary_f1_tol1 |
| --- | --- | --- | --- | --- | --- |
| official_ftw_ccby_zero_shot | 22 | 0.021 | 1 | 0.015 | 0.427 |
| fused_teacher_plus_rwanda_boundary_single_date | 19 | 0.018 | 2 | 0.017 | 0.443 |
| fused_teacher_plus_rwanda_boundary_two_date | 42 | 0.040 | 5 | 0.029 | 0.446 |

## Interpretation

The gate is a support decision, not a crop-classification score. A pass authorizes a direct Belle-Ile classification comparison on parcels matched under all three segmentation conditions. A failure remains an informative domain-shift result and keeps the existing PASTIS empirical geometry experiment as the primary Direction 1 analysis.

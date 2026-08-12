# Direction 1 empirical geometry fallback

Final decision: **fallback_authorized_for_primary_experiment**.

This is a labelled empirical simulation calibrated on the seven frozen Rwanda test tiles.
It is not direct neural inference on PASTIS. Crop labels were excluded from calibration,
perturbation, and Rwanda fidelity validation.

## Leave-one-tile-out fidelity

Decision: **fidelity_passed**.

| Condition | Metric | Rwanda | LOTO mean | Abs. error | Limit | Pass |
|---|---|---:|---:|---:|---:|:---:|
| `official_ftw_ccby_zero_shot` | `object_recall` | 0.290 | 0.283 | 0.007 | 0.100 | yes |
| `official_ftw_ccby_zero_shot` | `object_precision` | 0.178 | 0.166 | 0.012 | 0.120 | yes |
| `official_ftw_ccby_zero_shot` | `mean_matched_iou` | 0.717 | 0.717 | 0.000 | 0.100 | yes |
| `official_ftw_ccby_zero_shot` | `predicted_reference_count_ratio` | 1.630 | 1.708 | 0.077 | 0.250 | yes |
| `official_ftw_ccby_zero_shot` | `instance_boundary_f1_tol1` | 0.519 | 0.532 | 0.013 | 0.150 | yes |
| `official_ftw_ccby_zero_shot` | `object_recall_T1_small` | 0.152 | 0.143 | 0.009 | 0.150 | yes |
| `official_ftw_ccby_zero_shot` | `object_recall_T2_medium` | 0.283 | 0.299 | 0.016 | 0.150 | yes |
| `official_ftw_ccby_zero_shot` | `object_recall_T3_large` | 0.435 | 0.407 | 0.028 | 0.150 | yes |
| `fused_teacher_plus_rwanda_boundary_single_date` | `object_recall` | 0.188 | 0.193 | 0.005 | 0.100 | yes |
| `fused_teacher_plus_rwanda_boundary_single_date` | `object_precision` | 0.239 | 0.242 | 0.003 | 0.120 | yes |
| `fused_teacher_plus_rwanda_boundary_single_date` | `mean_matched_iou` | 0.717 | 0.712 | 0.005 | 0.100 | yes |
| `fused_teacher_plus_rwanda_boundary_single_date` | `predicted_reference_count_ratio` | 0.790 | 0.798 | 0.009 | 0.250 | yes |
| `fused_teacher_plus_rwanda_boundary_single_date` | `instance_boundary_f1_tol1` | 0.703 | 0.709 | 0.006 | 0.150 | yes |
| `fused_teacher_plus_rwanda_boundary_single_date` | `object_recall_T1_small` | 0.043 | 0.041 | 0.003 | 0.150 | yes |
| `fused_teacher_plus_rwanda_boundary_single_date` | `object_recall_T2_medium` | 0.152 | 0.162 | 0.010 | 0.150 | yes |
| `fused_teacher_plus_rwanda_boundary_single_date` | `object_recall_T3_large` | 0.370 | 0.376 | 0.006 | 0.150 | yes |
| `fused_teacher_plus_rwanda_boundary_two_date` | `object_recall` | 0.181 | 0.189 | 0.008 | 0.100 | yes |
| `fused_teacher_plus_rwanda_boundary_two_date` | `object_precision` | 0.245 | 0.268 | 0.022 | 0.120 | yes |
| `fused_teacher_plus_rwanda_boundary_two_date` | `mean_matched_iou` | 0.688 | 0.676 | 0.012 | 0.100 | yes |
| `fused_teacher_plus_rwanda_boundary_two_date` | `predicted_reference_count_ratio` | 0.739 | 0.705 | 0.034 | 0.250 | yes |
| `fused_teacher_plus_rwanda_boundary_two_date` | `instance_boundary_f1_tol1` | 0.654 | 0.682 | 0.028 | 0.150 | yes |
| `fused_teacher_plus_rwanda_boundary_two_date` | `object_recall_T1_small` | 0.065 | 0.067 | 0.001 | 0.150 | yes |
| `fused_teacher_plus_rwanda_boundary_two_date` | `object_recall_T2_medium` | 0.217 | 0.226 | 0.009 | 0.150 | yes |
| `fused_teacher_plus_rwanda_boundary_two_date` | `object_recall_T3_large` | 0.261 | 0.274 | 0.013 | 0.150 | yes |

## PASTIS100 support

Decision: **pastis100_support_passed**.

| Empirical condition | Matched | Match rate | Patches | Min fold | Precision | IoU |
|---|---:|---:|---:|---:|---:|---:|
| `empirical_rwanda_teacher` | 1147 | 0.295 | 100 | 125 | 0.181 | 0.719 |
| `empirical_rwanda_single_date` | 797 | 0.205 | 100 | 80 | 0.261 | 0.711 |
| `empirical_rwanda_two_date` | 726 | 0.186 | 99 | 76 | 0.259 | 0.684 |

Common matched reference parcels: **576**; crop classes with at least ten: **10**.

The full PASTIS-R download is authorized only when both the Rwanda fidelity gate and
the PASTIS100 support gate pass.

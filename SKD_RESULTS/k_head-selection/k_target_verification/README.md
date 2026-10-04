# Frozen Harris K-target verification

Harris was selected from the original clean 120-image calibration at `SKD_RESULTS/k_head_selection/pilot_calibration_v1/calibration`. The archive directory uses k_head_selection (underscore); outputs use the requested k_head-selection spelling. The original archived synthetic_split.csv defines the exact 120 processed filenames; every image is additionally checked against clean naming, manifest metadata and GT counts. synthetic_k_target_counts.csv lists every filename. The larger expanded dataset and expanded calibration are not used for parameter selection. This verifies the actual RGB tensor -> Harris -> Gaussian heatmap KTargetGenerator, not just a separate detector. The reusable reference is the same Harris implementation used in the first calibration: float32 grayscale, dilation local maxima and response > 0.05 * maximum. Archived real counts are explicitly the PILOT CALIBRATED transfer, not baseline counts. There was no hyperparameter optimisation; real_20 did not select teacher parameters. Equal detection counts do not establish correct GT localisation. Original precision/recall/F1/localisation remain primary detector-selection evidence. Protected sources and archived results are checked by SHA-256 and modification time.

| Shape | N | Mean GT | Mean Harris Count | Mean Count Error | Mean Abs. Error |
|---|---|---|---|---|---|
| Triangle | 20 | 3.000 | 5.800 | 2.800 | 2.800 |
| Square | 20 | 4.000 | 7.300 | 3.300 | 3.300 |
| Rectangle | 20 | 4.000 | 6.750 | 2.750 | 2.750 |
| Pentagon | 20 | 5.000 | 8.250 | 3.250 | 3.250 |
| Hexagon | 20 | 6.000 | 10.100 | 4.100 | 4.100 |
| Circle | 20 | 0.000 | 5.900 | 5.900 | 5.900 |

| Image | Archived Calibrated Harris Count | Current K-target Count | Difference |
|---|---|---|---|
| 01_kitti06_trees_000100.jpg | 72 | 72 | 0 |
| 02_kitti06_trees_000500.jpg | 340 | 340 | 0 |
| 03_kitti06_trees_001100.jpg | 165 | 165 | 0 |
| 04_kitti_urban_seq00_000825.jpg | 313 | 313 | 0 |
| 05_kitti_highway_seq01_000300.jpg | 47 | 47 | 0 |
| 06_kitti06_dark_longer_000800.jpg | 438 | 438 | 0 |
| 07_mapillary_urban.jpg | 366 | 366 | 0 |
| 08_mapillary_street.jpg | 518 | 518 | 0 |
| 09_mapillary_snow_clutter.jpg | 3341 | 3341 | 0 |
| 10_4seasons_business_fall.jpg | 633 | 633 | 0 |
| 11_4seasons_business_winter.jpg | 113 | 113 | 0 |
| 12_4seasons_garage_2020_12_22.jpg | 46 | 46 | 0 |
| 13_4seasons_garage_2021_02_25.jpg | 87 | 87 | 0 |
| 14_4seasons_neighborhood1.jpg | 104 | 104 | 0 |
| 15_4seasons_neighborhood3.jpg | 102 | 102 | 0 |
| 16_carla_pair_01_extreme_rain_fog_002790.jpg | 45 | 45 | 0 |
| 17_carla_pair_02_deep_night_002790.jpg | 38 | 38 | 0 |
| 18_carla_pair_03_dense_fog_overcast_002790.jpg | 74 | 74 | 0 |
| 19_carla_pair_04_extreme_sunset_glare_002790.jpg | 54 | 54 | 0 |
| 20_carla_pair_05_clear_noon_repeat_002790.jpg | 525 | 525 | 0 |

| Comparison | Value |
|---|---|
| Synthetic images compared | 120 |
| Exact count matches | 120 |
| Count mismatches | 0 |
| Mean absolute count difference | 0.000 |
| Max absolute count difference | 0 |

No per-image synthetic counts were archived. Reference counts are a frozen-parameter reproducibility rerun of skd.tools.k_detector_benchmark.detect_harris; no grid search. Exact coordinate-array matches: 120/120.

Frozen Harris parameters:
```json
{
  "blockSize": 5,
  "ksize": 5,
  "k": 0.04,
  "response_threshold_fraction": 0.05
}
```

Archived first-calibration Harris metrics:
| Metric | Calibration | Validation |
|---|---|---|
| precision | 0.496575 | 0.483221 |
| recall | 0.993151 | 0.972973 |
| f1 | 0.662100 | 0.645740 |
| mean_localisation_error | 1.173772 | 1.169119 |
| false_positives_per_image | 3.675000 | 3.850000 |
| Detector | Precision | Recall | F1 | Loc Error px | FP/Image | Circle FP/Image |
|---|---|---|---|---|---|---|
| Harris | 0.483 | 0.973 | 0.646 | 1.169 | 3.850 | 7.000 |
| SuperPoint | 0.185 | 1.000 | 0.313 | 0.631 | 16.250 | 36.167 |

SuperPoint by shape — all 120 clean images (secondary descriptive result):

| Shape | Images | Precision | Recall | F1 | Loc Error px | Mean Detections |
|---|---|---|---|---|---|---|
| Triangle | 20 | 0.195 | 1.000 | 0.327 | 0.669 | 15.350 |
| Square | 20 | 0.196 | 1.000 | 0.327 | 0.566 | 20.450 |
| Rectangle | 20 | 0.201 | 1.000 | 0.335 | 0.544 | 19.900 |
| Pentagon | 20 | 0.316 | 1.000 | 0.481 | 0.590 | 15.800 |
| Hexagon | 20 | 0.357 | 1.000 | 0.526 | 0.518 | 16.800 |
| Circle | 20 | N/A | N/A | N/A | N/A | 36.750 |

Circle total false positives over 20 clean images: 735.

| Image | Harris Count | SuperPoint Count | SP/Harris Ratio |
|---|---|---|---|
| 01_kitti06_trees_000100.jpg | 72 | 831 | 11.542 |
| 02_kitti06_trees_000500.jpg | 340 | 1085 | 3.191 |
| 03_kitti06_trees_001100.jpg | 165 | 848 | 5.139 |
| 04_kitti_urban_seq00_000825.jpg | 313 | 907 | 2.898 |
| 05_kitti_highway_seq01_000300.jpg | 47 | 420 | 8.936 |
| 06_kitti06_dark_longer_000800.jpg | 438 | 1312 | 2.995 |
| 07_mapillary_urban.jpg | 366 | 10238 | 27.973 |
| 08_mapillary_street.jpg | 518 | 13512 | 26.085 |
| 09_mapillary_snow_clutter.jpg | 3341 | 16435 | 4.919 |
| 10_4seasons_business_fall.jpg | 633 | 838 | 1.324 |
| 11_4seasons_business_winter.jpg | 113 | 726 | 6.425 |
| 12_4seasons_garage_2020_12_22.jpg | 46 | 576 | 12.522 |
| 13_4seasons_garage_2021_02_25.jpg | 87 | 751 | 8.632 |
| 14_4seasons_neighborhood1.jpg | 104 | 706 | 6.788 |
| 15_4seasons_neighborhood3.jpg | 102 | 427 | 4.186 |
| 16_carla_pair_01_extreme_rain_fog_002790.jpg | 45 | 518 | 11.511 |
| 17_carla_pair_02_deep_night_002790.jpg | 38 | 1522 | 40.053 |
| 18_carla_pair_03_dense_fog_overcast_002790.jpg | 74 | 448 | 6.054 |
| 19_carla_pair_04_extreme_sunset_glare_002790.jpg | 54 | 1620 | 30.000 |
| 20_carla_pair_05_clear_noon_repeat_002790.jpg | 525 | 1729 | 3.293 |

| Detector | Mean Keypoints/Image | Median Keypoints/Image | Min | Max |
|---|---|---|---|---|
| Harris | 371.050 | 108.500 | 38 | 3341 |
| SuperPoint | 2772.450 | 843.000 | 420 | 16435 |


held-out F1: Harris has the higher value (Harris 0.646, SuperPoint 0.313).

held-out precision: Harris has the higher value (Harris 0.483, SuperPoint 0.185).

held-out recall: SuperPoint has the higher value (Harris 0.973, SuperPoint 1.000).

matched-point localisation error: SuperPoint has the lower value (Harris 1.169, SuperPoint 0.631).

Real mean density: Harris 371.050, SuperPoint 2772.450; counts are not accuracy.

Circle negative control across all 20 clean circles: 735.0 false positives, 36.750 per image; primary held-out circle FP/image is 36.167 for SuperPoint versus 7.000 for Harris.

This clean synthetic benchmark and unlabelled real probe do not alone justify replacing Harris. SuperPoint's homographic-adaptation training can encode viewpoint-repeatability, which matters for SKD's intended K local-geometry / V viewpoint-robustness separation.

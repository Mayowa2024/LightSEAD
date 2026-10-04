# Fixed pretrained SuperPoint vs clean-pilot Harris

One off-the-shelf benchmark, no training, fine-tuning, threshold sweep or parameter selection. All 120 original clean samples are identified by the archived pilot split plus original naming and manifest metadata. Pilot archive: `SKD_RESULTS/k_head_selection/pilot_calibration_v1/calibration`. Primary comparison uses the exact original 40 held-out validation images; per-shape table uses all 120 as secondary description. The installed Transformers encoder and keypoint decoder run unchanged. Descriptor branch is skipped. All native images are processed at batch size 1, without resampling or padding. Pooling can omit up to 7 bottom/right pixels from the native score map on non-multiple-of-8 sizes; output coordinates remain in the native pixel frame. No package was installed. Pretrained weights were downloaded from Hugging Face; exact revision and checksums are recorded.

Model card: https://huggingface.co/magic-leap-community/superpoint

Configuration:
```json
{
  "implementation": "Hugging Face Transformers SuperPointForKeypointDetection",
  "repository": "https://github.com/huggingface/transformers",
  "package_version": "4.51.1",
  "torch_version": "2.8.0+cu129",
  "model_id": "magic-leap-community/superpoint",
  "model_revision": "734450e9ffe229074f5998494ddc615475cdb20a",
  "detection_threshold": 0.005,
  "nms_radius": 4,
  "max_keypoints": -1,
  "border_removal_distance": 4,
  "device": "cpu",
  "resize": false,
  "batch_size": 1,
  "grayscale": "SuperPointImageProcessor NTSC RGB conversion (0.2989,0.5870,0.1140); identical grayscale RGB channels preserved",
  "rescale_factor": 0.00392156862745098,
  "descriptors_computed": false,
  "score_map_geometry": "Three stride-2 pooling stages: native integer pixel grid, score-map dimensions floor(H/8)*8 x floor(W/8)*8; no padding or coordinate rescaling",
  "packages_installed": [],
  "weight_checksums": {
    "model.safetensors": "1daf35c4ed78b386f7a8d3744f8160e72a30a749360a04a27ae886ff5a3ce23e"
  }
}
```

Matching reuses the calibration greedy nearest-distance one-to-one helper, radius 3 px. Counts are micro-aggregated before precision/recall/F1. Localisation is mean matched distance, normalised by 3; no matches receive a conservative 3-pixel sentinel. CSV zero-denominator metrics are 0 by original calibration convention. Circle table entries use N/A because geometry has zero GT; its predictions are all false positives. Green rings mark SuperPoint predictions; magenta crosses mark GT.

Archived real Harris counts are pilot-calibrated transfer counts. Real images have no GT, so counts and visual appearance do not establish detection quality. SuperPoint was trained with synthetic geometry and homographic adaptation and can encode viewpoint-repeatability (https://arxiv.org/abs/1712.07629). It may therefore mix K local geometric quality and V viewpoint robustness. This experiment does not automatically replace Harris as the teacher.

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

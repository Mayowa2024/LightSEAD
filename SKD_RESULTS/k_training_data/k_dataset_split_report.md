# K-v1 dataset preparation

| Dataset | Train | Validation |
| --- | --- | --- |
| Mapillary | 2000 | 600 |
| KITTI | 1200 | 400 |
| 4Seasons | 1500 | 400 |
| RobotCar | 150 | 50 |
| Local ROS2 | 150 | 50 |
| TOTAL | 5000 | 1500 |

| Dataset | Train sequences/traversals | Validation sequences/traversals |
| --- | --- | --- |
| Mapillary | training | validation |
| KITTI | 00, 01, 02, 03, 04, 05, 07, 09, 10 | 08 |
| 4Seasons | recording_2020-03-26_13-32-55, recording_2020-10-07_14-53-52, recording_2020-10-08_09-30-57, recording_2020-12-22_11-54-24, recording_2020-12-22_12-04-35, recording_2021-02-25_13-39-06 | recording_2021-01-07_13-12-23, recording_2021-05-10_19-15-19 |
| RobotCar | 2019-01-10 partial centre RGB (first 60%) | 2019-01-10 partial centre RGB (last 20%) |
| Local ROS2 | extracted_images_ros2 (first 60%) | extracted_images_ros2 (last 20%) |

| Dataset | Split | Images | Mean K | Median K | Min K | Max K |
| --- | --- | --- | --- | --- | --- | --- |
| Mapillary | train | 2000 | 2653.494 | 1575.500 | 9 | 42881 |
| KITTI | train | 1200 | 324.622 | 281.000 | 12 | 1782 |
| 4Seasons | train | 1500 | 214.045 | 126.000 | 2 | 1288 |
| RobotCar | train | 150 | 604.967 | 472.000 | 238 | 1952 |
| Local ROS2 | train | 150 | 157.800 | 145.500 | 74 | 517 |
| Mapillary | val | 600 | 2659.508 | 1601.000 | 34 | 38282 |
| KITTI | val | 400 | 428.882 | 348.000 | 38 | 1704 |
| 4Seasons | val | 400 | 176.768 | 120.000 | 2 | 828 |
| RobotCar | val | 50 | 698.020 | 622.500 | 309 | 1174 |
| Local ROS2 | val | 50 | 139.740 | 138.000 | 88 | 482 |

| Dataset | Split | Main Resolution | Unique Resolutions |
| --- | --- | --- | --- |
| Mapillary | train | 3264x2448 | 81 |
| KITTI | train | 1226x370 | 3 |
| 4Seasons | train | 800x400 | 1 |
| RobotCar | train | 1280x960 | 1 |
| Local ROS2 | train | 640x480 | 1 |
| Mapillary | val | 3264x2448 | 56 |
| KITTI | val | 1226x370 | 1 |
| 4Seasons | val | 800x400 | 1 |
| RobotCar | val | 1280x960 | 1 |
| Local ROS2 | val | 640x480 | 1 |

Seed 42; Mapillary uses its official training/validation pools. Every sequential source is uniformly sampled across its assigned recording/block. KITTI 06 is excluded entirely; nine train sequences receive 133 or 134 images each. Six 4Seasons train recordings receive 250 images each; winter business-campus and May-evening traversals receive 200 validation images each. Holding out a recording prevents adjacent-frame leakage but does not guarantee geographically distinct scenes (e.g. fall/winter campus revisits).

RobotCar and local ROS2 use first-60% training and last-20% validation blocks with the intervening 20% unused. These remain within-recording splits, so scene revisits are still possible. Exact source-index boundaries and measured timestamp gaps are in temporal_buffers.csv.

The 20 probe images and every documented original source path are excluded. Source-byte SHA256 and decoded RGB hashes are unique across all 6500 selected images. All 6500 source images were fully decoded before running Harris. File statistics and source hashes are checked around label generation. Image orientation is the stored raster, with no EXIF rotation, resize or copy.

Native RGB is converted using OpenCV COLOR_RGB2GRAY and passed directly to the existing KTargetGenerator._detect_harris; this is the same uint8 grayscale input produced by its RGB-tensor wrapper. No additional detector implementation or heatmap is created. Caches contain int32 native [x,y] points, dimensions, source identity/hash and frozen parameters. Identical reruns validate/reuse existing caches without calling Harris again.

Zero-detection images remain included. These manifests and native caches are ready for a future loader that transforms image and points together before drawing dynamic heatmaps; the existing online-detection dataset class is deliberately unchanged in this task.

User-authorised exception: all 200 standalone local ROS2 samples are right-camera frames, confirmed by exact source-bag timestamp membership. They are not stereo duplicates paired with a selected left view. The original absolute no-right-frame assertion is replaced by zero KITTI/4Seasons right-camera frames plus exactly 200 explicitly documented ROS2 right-camera samples.


| Dataset | Unused buffer images | Train/val boundary gap (s) |
| --- | --- | --- |
| RobotCar | 118 | 24.063 |
| Local ROS2 | 1368 | 129.386 |

Final assertions:
```json
{
  "train_rows": 5000,
  "val_rows": 1500,
  "path_overlap": 0,
  "duplicate_sample_ids": 0,
  "duplicate_source_bytes": 0,
  "duplicate_decoded_pixels": 0,
  "real_20_overlap": 0,
  "CARLA_rows": 0,
  "KITTI_modified_rows": 0,
  "KITTI_variants_rows": 0,
  "KITTI_06_rows": 0,
  "stereo_right_duplicate_rows": 0,
  "right_camera_rows": 200,
  "authorised_standalone_ROS2_right_exception": true,
  "cached_train_labels": 5000,
  "cached_val_labels": 1500,
  "zero_keypoint_images": 0
}
```

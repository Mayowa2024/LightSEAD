# Local vision dataset inventory

| Dataset | Subset/Sequences | Usable Images | Main Resolution | Notes |
| --- | --- | --- | --- | --- |
| 4seasons | 8 | 156,448 | 800×400 | left: 78,224; right: 78,224; independent |
| CARLA | 5 | 30,706 | 1280×720 | left: 15,353; right: 15,353; independent |
| KITTI | 22 | 87,104 | 1241×376 | left: 43,552; right: 43,552; independent |
| KITTI_modified | 22 | 87,104 | 1241×376 | left: 43,552; right: 43,552; duplicate |
| KITTI_variants | 2 | 4,404 | 1226×370 | left: 2,202; right: 2,202; variant |
| Local extracted ROS2 | 1 | 6,837 | 640×480 | unknown: 6,837; independent |
| Mapillary | 3 | 25,000 | 3264×2448 | single: 25,000; independent |
| OxfordRobotCar | 1 | 584 | 1280×960 | centre: 584; independent |

TOTAL unique/independent usable images: 306,679

Left/single/centre/unknown independent pool: 169,550

| Dataset | Smallest Resolution | Largest Resolution | Unique Resolutions |
| --- | --- | --- | --- |
| 4seasons | 800×400 | 800×400 | 1 |
| CARLA | 1280×720 | 1280×720 | 1 |
| KITTI | 1226×370 | 1241×376 | 3 |
| KITTI_modified | 1226×370 | 1241×376 | 3 |
| KITTI_variants | 1226×370 | 1226×370 | 1 |
| Local extracted ROS2 | 640×480 | 640×480 | 1 |
| Mapillary | 640×480 | 6528×3680 | 205 |
| OxfordRobotCar | 1280×960 | 1280×960 | 1 |

Readable images: 398,187; unreadable/problematic: 0. Resolution extremes ordered by pixel area.

- KITTI, 4Seasons and CARLA contain dense sequential frames. Frame indices and timestamp-derived rates are saved separately; adjacent frames should not be treated as independent scenes.
- Mapillary provides broad street-image diversity and variable resolutions. 4Seasons adds seasonal/traversal variation. CARLA provides controlled appearance changes on a repeated route.
- Complete KITTI sequences and 4Seasons recordings are potential validation units; Mapillary already has named subsets. Hold out geography/route, not just weather, to avoid CARLA geometry overlap.
- KITTI_modified matches original KITTI in all filename sets and file sizes, plus five SHA256 samples per sequence/camera. Exclude it and KITTI_variants from independent totals. Repeated CARLA clear laps did not match sampled image hashes, so they remain available-file counts, with shared-route correlation explicitly noted.
- More than enough images are available for a 3k–5k K-training set, including left-camera-only choices. No sampling quantities or splits were created.
- Independent totals count files after identified copy/variant exclusions, not statistically independent scenes or a global content-deduplicated total. Stereo views and route repetitions remain correlated.
- Every image was opened for header readability and resolution; three evenly distributed images per group were fully decoded. Unsampled pixel corruption can remain undetected.
- Videos, archives and ROS bags were not extracted. OxfordRobotCar's 2014 folder has no supported extracted images; its partial 2019 RGB download is counted.

## Sequence/camera/condition detail

| Dataset | Subset | Camera | Condition | Relationship | Readable | Main resolution |
| --- | --- | --- | --- | --- | --- | --- |
| 4seasons | recording_2020-03-26_13-32-55 | left | neighborhood_1_train | independent | 11121 | 800×400 |
| 4seasons | recording_2020-03-26_13-32-55 | right | neighborhood_1_train | independent | 11121 | 800×400 |
| 4seasons | recording_2020-10-07_14-53-52 | left | neighborhood_3_train | independent | 9487 | 800×400 |
| 4seasons | recording_2020-10-07_14-53-52 | right | neighborhood_3_train | independent | 9487 | 800×400 |
| KITTI | 00 | left | original | independent | 4541 | 1241×376 |
| KITTI | 00 | right | original | independent | 4541 | 1241×376 |
| KITTI | 01 | left | original | independent | 1101 | 1241×376 |
| KITTI | 01 | right | original | independent | 1101 | 1241×376 |
| KITTI | 02 | left | original | independent | 4661 | 1241×376 |
| KITTI | 02 | right | original | independent | 4661 | 1241×376 |
| KITTI | 03 | left | original | independent | 801 | 1242×375 |
| KITTI | 03 | right | original | independent | 801 | 1242×375 |
| KITTI | 04 | left | original | independent | 271 | 1226×370 |
| KITTI | 04 | right | original | independent | 271 | 1226×370 |
| KITTI | 05 | left | original | independent | 2761 | 1226×370 |
| KITTI | 05 | right | original | independent | 2761 | 1226×370 |
| KITTI | 06 | left | original | independent | 1101 | 1226×370 |
| KITTI | 06 | right | original | independent | 1101 | 1226×370 |
| KITTI | 07 | left | original | independent | 1101 | 1226×370 |
| KITTI | 07 | right | original | independent | 1101 | 1226×370 |
| KITTI | 08 | left | original | independent | 4071 | 1226×370 |
| KITTI | 08 | right | original | independent | 4071 | 1226×370 |
| KITTI | 09 | left | original | independent | 1591 | 1226×370 |
| KITTI | 09 | right | original | independent | 1591 | 1226×370 |
| KITTI | 10 | left | original | independent | 1201 | 1226×370 |
| KITTI | 10 | right | original | independent | 1201 | 1226×370 |
| KITTI | 11 | left | original | independent | 921 | 1226×370 |
| KITTI | 11 | right | original | independent | 921 | 1226×370 |
| KITTI | 12 | left | original | independent | 1061 | 1226×370 |
| KITTI | 12 | right | original | independent | 1061 | 1226×370 |
| KITTI | 13 | left | original | independent | 3281 | 1241×376 |
| KITTI | 13 | right | original | independent | 3281 | 1241×376 |
| KITTI | 14 | left | original | independent | 631 | 1241×376 |
| KITTI | 14 | right | original | independent | 631 | 1241×376 |
| KITTI | 15 | left | original | independent | 1901 | 1241×376 |
| KITTI | 15 | right | original | independent | 1901 | 1241×376 |
| KITTI | 16 | left | original | independent | 1731 | 1241×376 |
| KITTI | 16 | right | original | independent | 1731 | 1241×376 |
| KITTI | 17 | left | original | independent | 491 | 1241×376 |
| KITTI | 17 | right | original | independent | 491 | 1241×376 |
| KITTI | 18 | left | original | independent | 1801 | 1241×376 |
| KITTI | 18 | right | original | independent | 1801 | 1241×376 |
| KITTI | 19 | left | original | independent | 4981 | 1241×376 |
| KITTI | 19 | right | original | independent | 4981 | 1241×376 |
| KITTI | 20 | left | original | independent | 831 | 1241×376 |
| KITTI | 20 | right | original | independent | 831 | 1241×376 |
| KITTI | 21 | left | original | independent | 2721 | 1241×376 |
| KITTI | 21 | right | original | independent | 2721 | 1241×376 |
| KITTI_modified | 00 | left | 00 | duplicate | 4541 | 1241×376 |
| KITTI_modified | 00 | right | 00 | duplicate | 4541 | 1241×376 |
| KITTI_modified | 01 | left | 01 | duplicate | 1101 | 1241×376 |
| KITTI_modified | 01 | right | 01 | duplicate | 1101 | 1241×376 |
| KITTI_modified | 02 | left | 02 | duplicate | 4661 | 1241×376 |
| KITTI_modified | 02 | right | 02 | duplicate | 4661 | 1241×376 |
| KITTI_modified | 03 | left | 03 | duplicate | 801 | 1242×375 |
| KITTI_modified | 03 | right | 03 | duplicate | 801 | 1242×375 |
| KITTI_modified | 04 | left | 04 | duplicate | 271 | 1226×370 |
| KITTI_modified | 04 | right | 04 | duplicate | 271 | 1226×370 |
| KITTI_modified | 05 | left | 05 | duplicate | 2761 | 1226×370 |
| KITTI_modified | 05 | right | 05 | duplicate | 2761 | 1226×370 |
| KITTI_modified | 06 | left | 06 | duplicate | 1101 | 1226×370 |
| KITTI_modified | 06 | right | 06 | duplicate | 1101 | 1226×370 |
| KITTI_modified | 07 | left | 07 | duplicate | 1101 | 1226×370 |
| KITTI_modified | 07 | right | 07 | duplicate | 1101 | 1226×370 |
| KITTI_modified | 08 | left | 08 | duplicate | 4071 | 1226×370 |
| KITTI_modified | 08 | right | 08 | duplicate | 4071 | 1226×370 |
| KITTI_modified | 09 | left | 09 | duplicate | 1591 | 1226×370 |
| KITTI_modified | 09 | right | 09 | duplicate | 1591 | 1226×370 |
| KITTI_modified | 10 | left | 10 | duplicate | 1201 | 1226×370 |
| KITTI_modified | 10 | right | 10 | duplicate | 1201 | 1226×370 |
| KITTI_modified | 11 | left | 11 | duplicate | 921 | 1226×370 |
| KITTI_modified | 11 | right | 11 | duplicate | 921 | 1226×370 |
| KITTI_modified | 12 | left | 12 | duplicate | 1061 | 1226×370 |
| KITTI_modified | 12 | right | 12 | duplicate | 1061 | 1226×370 |
| KITTI_modified | 13 | left | 13 | duplicate | 3281 | 1241×376 |
| KITTI_modified | 13 | right | 13 | duplicate | 3281 | 1241×376 |
| KITTI_modified | 14 | left | 14 | duplicate | 631 | 1241×376 |
| KITTI_modified | 14 | right | 14 | duplicate | 631 | 1241×376 |
| KITTI_modified | 15 | left | 15 | duplicate | 1901 | 1241×376 |
| KITTI_modified | 15 | right | 15 | duplicate | 1901 | 1241×376 |
| KITTI_modified | 16 | left | 16 | duplicate | 1731 | 1241×376 |
| KITTI_modified | 16 | right | 16 | duplicate | 1731 | 1241×376 |
| KITTI_modified | 17 | left | 17 | duplicate | 491 | 1241×376 |
| KITTI_modified | 17 | right | 17 | duplicate | 491 | 1241×376 |
| KITTI_modified | 18 | left | 18 | duplicate | 1801 | 1241×376 |
| KITTI_modified | 18 | right | 18 | duplicate | 1801 | 1241×376 |
| KITTI_modified | 19 | left | 19 | duplicate | 4981 | 1241×376 |
| KITTI_modified | 19 | right | 19 | duplicate | 4981 | 1241×376 |
| KITTI_modified | 20 | left | 20 | duplicate | 831 | 1241×376 |
| KITTI_modified | 20 | right | 20 | duplicate | 831 | 1241×376 |
| KITTI_modified | 21 | left | 21 | duplicate | 2721 | 1241×376 |
| KITTI_modified | 21 | right | 21 | duplicate | 2721 | 1241×376 |
| KITTI_variants | 06_dark_loopregion | left | 06_dark_loopregion | variant | 1101 | 1226×370 |
| KITTI_variants | 06_dark_loopregion | right | 06_dark_loopregion | variant | 1101 | 1226×370 |
| KITTI_variants | 06_dark_longer | left | 06_dark_longer | variant | 1101 | 1226×370 |
| KITTI_variants | 06_dark_longer | right | 06_dark_longer | variant | 1101 | 1226×370 |
| Mapillary | testing | single | mixed street scenes | independent | 5000 | 3264×2448 |
| Mapillary | training | single | mixed street scenes | independent | 18000 | 3264×2448 |
| Mapillary | validation | single | mixed street scenes | independent | 2000 | 3264×2448 |
| OxfordRobotCar | 2019-01-10 partial centre RGB | centre | unknown | independent | 584 | 1280×960 |
| 4seasons | recording_2020-10-08_09-30-57 | left | business fall | independent | 17280 | 800×400 |
| 4seasons | recording_2020-10-08_09-30-57 | right | business fall | independent | 17280 | 800×400 |
| 4seasons | recording_2021-01-07_13-12-23 | left | business winter | independent | 12023 | 800×400 |
| 4seasons | recording_2021-01-07_13-12-23 | right | business winter | independent | 12023 | 800×400 |
| 4seasons | recording_2020-12-22_11-54-24 | left | garage December | independent | 9775 | 800×400 |
| 4seasons | recording_2020-12-22_11-54-24 | right | garage December | independent | 9775 | 800×400 |
| 4seasons | recording_2020-12-22_12-04-35 | left | garage December | independent | 7793 | 800×400 |
| 4seasons | recording_2020-12-22_12-04-35 | right | garage December | independent | 7793 | 800×400 |
| 4seasons | recording_2021-02-25_13-39-06 | left | garage February | independent | 5488 | 800×400 |
| 4seasons | recording_2021-02-25_13-39-06 | right | garage February | independent | 5488 | 800×400 |
| 4seasons | recording_2021-05-10_19-15-19 | left | May evening | independent | 5257 | 800×400 |
| 4seasons | recording_2021-05-10_19-15-19 | right | May evening | independent | 5257 | 800×400 |
| Local extracted ROS2 | extracted_images_ros2 | unknown | unknown | independent | 6837 | 640×480 |
| CARLA | pair_01_extreme_rain_fog | left | ClearNoon; lap=0 | independent | 1520 | 1280×720 |
| CARLA | pair_01_extreme_rain_fog | left | ExtremeRainFog; lap=1 | independent | 1551 | 1280×720 |
| CARLA | pair_01_extreme_rain_fog | right | ClearNoon; lap=0 | independent | 1520 | 1280×720 |
| CARLA | pair_01_extreme_rain_fog | right | ExtremeRainFog; lap=1 | independent | 1551 | 1280×720 |
| CARLA | pair_02_deep_night | left | ClearNoon; lap=0 | independent | 1520 | 1280×720 |
| CARLA | pair_02_deep_night | left | DeepNight; lap=1 | independent | 1550 | 1280×720 |
| CARLA | pair_02_deep_night | right | ClearNoon; lap=0 | independent | 1520 | 1280×720 |
| CARLA | pair_02_deep_night | right | DeepNight; lap=1 | independent | 1550 | 1280×720 |
| CARLA | pair_03_dense_fog_overcast | left | ClearNoon; lap=0 | independent | 1520 | 1280×720 |
| CARLA | pair_03_dense_fog_overcast | left | DenseFogOvercast; lap=1 | independent | 1550 | 1280×720 |
| CARLA | pair_03_dense_fog_overcast | right | ClearNoon; lap=0 | independent | 1520 | 1280×720 |
| CARLA | pair_03_dense_fog_overcast | right | DenseFogOvercast; lap=1 | independent | 1550 | 1280×720 |
| CARLA | pair_04_extreme_sunset_glare | left | ClearNoon; lap=0 | independent | 1520 | 1280×720 |
| CARLA | pair_04_extreme_sunset_glare | left | ExtremeSunsetGlare; lap=1 | independent | 1551 | 1280×720 |
| CARLA | pair_04_extreme_sunset_glare | right | ClearNoon; lap=0 | independent | 1520 | 1280×720 |
| CARLA | pair_04_extreme_sunset_glare | right | ExtremeSunsetGlare; lap=1 | independent | 1551 | 1280×720 |
| CARLA | pair_05_clear_noon_repeat | left | ClearNoon; lap=0 | independent | 1520 | 1280×720 |
| CARLA | pair_05_clear_noon_repeat | left | ClearNoon; lap=1 | independent | 1551 | 1280×720 |
| CARLA | pair_05_clear_noon_repeat | right | ClearNoon; lap=0 | independent | 1520 | 1280×720 |
| CARLA | pair_05_clear_noon_repeat | right | ClearNoon; lap=1 | independent | 1551 | 1280×720 |

## Search scope

- /home/teleopbike/Documents/slam_experiments/datasets: exists=True
- /home/teleopbike/Documents/mapillary vistas dataset: exists=True
- /home/teleopbike/Downloads: exists=True
- /home/teleopbike/Documents/extracted_images_ros2: exists=True
- /home/teleopbike/Documents/ZED: exists=True
- /home/teleopbike/Documents/rosbags: exists=True
- /media/teleopbike/Windows/Users/teleo/OneDrive - Oxford Brookes University/Natalie Mouradian's files - carla_slam_data_retry: exists=True

## Duplicate evidence

- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/00/image_0: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/00/image_1: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/01/image_0: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/01/image_1: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/02/image_0: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/02/image_1: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/03/image_0: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/03/image_1: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/04/image_0: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/04/image_1: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/05/image_0: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/05/image_1: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/06/image_0: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/06/image_1: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/07/image_0: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/07/image_1: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/08/image_0: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/08/image_1: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/09/image_0: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/09/image_1: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/10/image_0: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/10/image_1: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/11/image_0: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/11/image_1: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/12/image_0: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/12/image_1: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/13/image_0: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/13/image_1: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/14/image_0: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/14/image_1: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/15/image_0: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/15/image_1: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/16/image_0: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/16/image_1: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/17/image_0: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/17/image_1: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/18/image_0: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/18/image_1: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/19/image_0: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/19/image_1: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/20/image_0: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/20/image_1: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/21/image_0: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /home/teleopbike/Documents/slam_experiments/datasets/KITTI_modified/dataset/sequences/21/image_1: All filename sets match=True; all sizes match=True; 5 sampled SHA256 matches=True; not exhaustive content deduplication.
- /media/teleopbike/Windows/Users/teleo/OneDrive - Oxford Brookes University/Natalie Mouradian's files - carla_slam_data_retry/pair_02_deep_night/image_0: All filename sets match=True; all sizes match=False; 5 sampled SHA256 matches=False; not exhaustive content deduplication.
- /media/teleopbike/Windows/Users/teleo/OneDrive - Oxford Brookes University/Natalie Mouradian's files - carla_slam_data_retry/pair_02_deep_night/image_1: All filename sets match=True; all sizes match=False; 5 sampled SHA256 matches=False; not exhaustive content deduplication.
- /media/teleopbike/Windows/Users/teleo/OneDrive - Oxford Brookes University/Natalie Mouradian's files - carla_slam_data_retry/pair_03_dense_fog_overcast/image_0: All filename sets match=True; all sizes match=False; 5 sampled SHA256 matches=False; not exhaustive content deduplication.
- /media/teleopbike/Windows/Users/teleo/OneDrive - Oxford Brookes University/Natalie Mouradian's files - carla_slam_data_retry/pair_03_dense_fog_overcast/image_1: All filename sets match=True; all sizes match=False; 5 sampled SHA256 matches=False; not exhaustive content deduplication.
- /media/teleopbike/Windows/Users/teleo/OneDrive - Oxford Brookes University/Natalie Mouradian's files - carla_slam_data_retry/pair_04_extreme_sunset_glare/image_0: All filename sets match=True; all sizes match=False; 5 sampled SHA256 matches=False; not exhaustive content deduplication.
- /media/teleopbike/Windows/Users/teleo/OneDrive - Oxford Brookes University/Natalie Mouradian's files - carla_slam_data_retry/pair_04_extreme_sunset_glare/image_1: All filename sets match=True; all sizes match=False; 5 sampled SHA256 matches=False; not exhaustive content deduplication.
- /media/teleopbike/Windows/Users/teleo/OneDrive - Oxford Brookes University/Natalie Mouradian's files - carla_slam_data_retry/pair_05_clear_noon_repeat/image_0: All filename sets match=True; all sizes match=False; 5 sampled SHA256 matches=False; not exhaustive content deduplication.
- /media/teleopbike/Windows/Users/teleo/OneDrive - Oxford Brookes University/Natalie Mouradian's files - carla_slam_data_retry/pair_05_clear_noon_repeat/image_1: All filename sets match=True; all sizes match=False; 5 sampled SHA256 matches=False; not exhaustive content deduplication.

## CARLA pose correspondence

| Recording | Shared indices | Median distance (m) | Max distance (m) | Max yaw (degrees) |
| --- | --- | --- | --- | --- |
| pair_01_extreme_rain_fog | 3071 | 0.0 | 0.0 | 0.0 |
| pair_02_deep_night | 3070 | 3.433167454690366e-05 | 0.2270548342275957 | 2.122772216796875 |
| pair_03_dense_fog_overcast | 3070 | 0.0001121240057539972 | 0.510325132550784 | 4.0670623779296875 |
| pair_04_extreme_sunset_glare | 3071 | 0.0 | 0.0 | 0.0 |
| pair_05_clear_noon_repeat | 3071 | 2.7508199523655717e-05 | 0.0024724212266698763 | 0.0338740348815918 |

Matching-index vehicle poses differ by at most 0.511 m and 4.068 degrees yaw across these recordings. Pair 04 poses match pair 01 exactly; this does not imply identical rendered pixels.

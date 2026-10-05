# K manifest-backed dataset runtime verification

PASS: 5000 training rows and 1500 validation rows; every image/cache path exists. All 6500 caches pass native dimension, [N,2] shape, count, finite-coordinate and bounds checks. CSV parsing occurs once per dataset initialisation.

Twelve representative source images were decoded, including the densest Mapillary image in each split. DataLoader batch_size=1 retained variable resolutions. Images and targets are float32, finite and in [0,1], with matching spatial dimensions. Aspect ratio is preserved to integer-pixel rounding; max_long_side=960; native-small images are not upscaled. Actual per-axis ratios map floating coordinates before Gaussian rendering with sigma=1.5, radius=4 and pixelwise maximum overlap. Edge centres are clipped to valid pixel centres, matching the existing renderer. Cached coordinates and point multiplicity are retained.

detect_keypoints, _detect_harris and cv2.cornerHarris were blocked for the entire verification, with zero calls. No teacher detection or native heatmap resizing occurs. All manifest/cache content hashes and modification times are unchanged; representative source files are unchanged. KLoss, source images, teacher parameters and split allocations remain unchanged.

Positive fraction uses target >= 0.05. It counts heatmap pixels, not Harris points. The manifest_path interface replaces the old image_root debug interface; the old overfit train.py caller will need a separate update before using this loader.

| Split | Dataset | Native Size (HxW) | Network Size (HxW) | Harris Points | Positive Fraction |
|---|---|---|---|---|---|
| train | 4Seasons | 400x800 | 400x800 | 96 | 0.011900 |
| train | KITTI | 376x1241 | 291x960 | 587 | 0.060370 |
| train | Local ROS2 | 480x640 | 480x640 | 146 | 0.016663 |
| train | Mapillary | 2448x3264 | 720x960 | 9547 | 0.160084 |
| train | RobotCar | 960x1280 | 720x960 | 348 | 0.016314 |
| train | Mapillary | 2448x3264 | 720x960 | 42881 | 0.422394 |
| val | 4Seasons | 400x800 | 400x800 | 28 | 0.003644 |
| val | KITTI | 370x1226 | 290x960 | 607 | 0.067098 |
| val | Local ROS2 | 480x640 | 480x640 | 160 | 0.018490 |
| val | Mapillary | 1536x2048 | 720x960 | 1154 | 0.037529 |
| val | RobotCar | 960x1280 | 720x960 | 922 | 0.037186 |
| val | Mapillary | 3024x4032 | 720x960 | 38282 | 0.271357 |

| Split | Sample ID | Image Shape | Target Shape | Image Range | Target Range | Scale X | Scale Y | Count Check |
|---|---|---|---|---|---|---|---|---|
| train | 4seasons_b6b014ebaa69747f55116d3b | (3, 400, 800) | (1, 400, 800) | 0.003922–1.000000 | 0.000000–1.000000 | 1.000000 | 1.000000 | PASS |
| train | kitti_6610213d62c883c91e169c65 | (3, 291, 960) | (1, 291, 960) | 0.027535–1.000000 | 0.000000–0.999890 | 0.773570 | 0.773936 | PASS |
| train | local_ros2_1feb489ed31933e886113547 | (3, 480, 640) | (1, 480, 640) | 0.000000–1.000000 | 0.000000–1.000000 | 1.000000 | 1.000000 | PASS |
| train | mapillary_d173acdc4f682cb2d1a57aeb | (3, 720, 960) | (1, 720, 960) | 0.000097–1.000000 | 0.000000–1.000000 | 0.294118 | 0.294118 | PASS |
| train | robotcar_b00dbbd24b8806a1e473ebbc | (3, 720, 960) | (1, 720, 960) | 0.016821–1.000000 | 0.000000–1.000000 | 0.750000 | 0.750000 | PASS |
| train | mapillary_8c148d3b40381fdd24e93161 | (3, 720, 960) | (1, 720, 960) | 0.000000–1.000000 | 0.000000–1.000000 | 0.294118 | 0.294118 | PASS |
| val | 4seasons_9b4fc0f118452a478c8d89e1 | (3, 400, 800) | (1, 400, 800) | 0.003922–0.972549 | 0.000000–1.000000 | 1.000000 | 1.000000 | PASS |
| val | kitti_9eb85ca80751e237c1546e2f | (3, 290, 960) | (1, 290, 960) | 0.023645–1.000000 | 0.000000–0.999998 | 0.783034 | 0.783784 | PASS |
| val | local_ros2_25640c0b3c91d0aa735a3d2a | (3, 480, 640) | (1, 480, 640) | 0.000000–1.000000 | 0.000000–1.000000 | 1.000000 | 1.000000 | PASS |
| val | mapillary_71bd45a4ad5c6dd02b234fe3 | (3, 720, 960) | (1, 720, 960) | 0.001723–1.000000 | 0.000000–0.999783 | 0.468750 | 0.468750 | PASS |
| val | robotcar_f9f80595035902491074ed4a | (3, 720, 960) | (1, 720, 960) | 0.011765–1.000000 | 0.000000–1.000000 | 0.750000 | 0.750000 | PASS |
| val | mapillary_7dee4ad551a14f59e84f713e | (3, 720, 960) | (1, 720, 960) | 0.000000–1.000000 | 0.000000–1.000000 | 0.238095 | 0.238095 | PASS |

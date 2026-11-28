# LightSEAD

LightSEAD is a single-image keypoint detector with 84,289 learned parameters.
Full and Coarse share the same weights. Coarse reduces the network input to
half resolution and maps detections back to the original image coordinates.

## Run inference

Use Python 3.10 or newer.

```bash
python -m pip install -r requirements.txt
python infer.py image.jpg --mode full --output keypoints.npz
python infer.py image.jpg --mode coarse --max-points 1000 --output coarse.npz
python infer.py image.jpg --nms-radius 1 --output peaks.npz
```

The CLI uses CUDA when available. Pass `--device cpu` to run on the CPU.
The default score threshold is 0.5 with no NMS or point cap. When a cap is
specified, the detector keeps up to that many points in descending score order.
Use `--nms-radius 1` for a 3 × 3 local-maximum filter before the point cap.
The radius is measured on the response map, which has half the network input
resolution in Coarse mode. Equal-scoring local maxima are retained.

Each output archive contains `xy` (an N × 2 array of original-image pixel
coordinates) and `scores` (N detection scores).

### Spatially balanced NMS

```bash
python infer.py image.jpg --mode full --spatial-balanced --output balanced.npz
python infer.py image.jpg --mode coarse --spatial-balanced --output coarse-balanced.npz
```

This mode divides the original image into a 16 × 8 grid. Each cell selects
its highest-scoring available points and suppresses neighbours within four
original-image pixels inside that cell. The default budget is 500 points
(three or four per cell). Use `--max-points` to set a different budget.
Cells with insufficient candidates return fewer points. Results are ordered
by cell, then by selection order within that cell. This mode uses the dense
response map without a score threshold.

## Reproduce KITTI 06 pose evaluation

Use the KITTI Odometry grayscale images, calibration, and ground-truth poses.
Pass the directory containing `sequences/06/image_0/`, `sequences/06/calib.txt`,
and `poses/06.txt`. The evaluator uses CUDA for LightSEAD in PyTorch FP32
and eight OpenCV threads for forward–backward KLT and visual pose estimation.
Verified with PyTorch 2.8, torchvision 0.23, and OpenCV 4.10.

```bash
python -m pip install opencv-python torchvision
python evaluate_kitti06.py /path/to/KITTI/dataset --mode full --output kitti06_full.csv
python evaluate_kitti06.py /path/to/KITTI/dataset --mode coarse --output kitti06_coarse.csv
```

The evaluation covers 1,100 consecutive pairs with a 500-point spatial budget.
Pose AUC uses the maximum of the rotation error and the sign-folded
translation-direction error. Full is the default mode.

| Mode | Pose AUC @5° / @10° / @20° |
| --- | --- |
| Full | 65.74 / 81.45 / 90.43 |
| Coarse | 62.95 / 80.27 / 89.90 |

## Export the detector

Use PyTorch 2.6 or newer for export. The ONNX model takes a fixed-size
`1 × 3 × H × W` RGB float32 tensor in [0, 1] and returns detector logits
at that resolution. Choose the input dimensions after resizing for Full
or Coarse. Preprocessing and keypoint selection are handled by the caller.

```bash
python -m pip install onnx onnxruntime
python export_onnx.py lightsead.onnx --height 480 --width 640
python export_onnx.py lightsead_fp16.onnx --height 480 --width 640 --fp16
python build_tensorrt.py lightsead_fp16.onnx lightsead_fp16.plan
```

The FP16 graph keeps normalization and I/O in FP32. The engine builder
was verified with NVIDIA TensorRT 11. Build the engine on the target
system.

## SKD research background

## Motivation and Research Gap
Visual SLAM depends on local features that remain useful as the camera and environment change. Conventional
and learned keypoint detectors provide strong local features, but typically emphasise only subsets of the properties
required by a continuously operating SLAM frontend. Recent methods, for example, target semantic/global reliability,
computational efficiency, or large viewpoint variation individually. In practice, a visually strong point in the
current frame may still fail under substantial viewpoint change or perceptual degradation. Existing literature does
not appear to formulate keypoint detection explicitly around the joint set of SLAM-specific properties considered here:
local keypoint quality, viewpoint robustness, appearance robustness, and, in a broader formulation, landmark stability.
At the system level, many visual-SLAM pipelines begin with general-purpose local features and recover robustness
through additional matching, semantic, filtering, or dynamic-rejection modules. These additions can improve reliability
but increase computational and architectural complexity. SKD investigates whether more of this robustness can be
embedded directly into the detector, so that the initial feature set is already selected according to conditions under
which it is expected to remain useful for SLAM.

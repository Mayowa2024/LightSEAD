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

### KITTI 06 tracking example

![LightSEAD Full and Coarse SB-NMS tracks between KITTI 06 frames 000203 and 000204](assets/lightsead_kitti06_readme_matches.png)

Both modes select 500 source keypoints with spatially balanced NMS.
Forward–backward KLT retains 368 tracks for Full and 372 for Coarse.
Dots mark all retained endpoints, with one connecting line per occupied
display cell to keep the matches readable.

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

| Mode | Backend | Pose AUC @5° / @10° / @20° (%) |
| --- | --- | --- |
| Full | PyTorch FP32 | 65.74 / 81.45 / 90.43 |
| Full | TensorRT FP16 | 65.37 / 81.44 / 90.47 |
| Coarse | PyTorch FP32 | 62.95 / 80.27 / 89.90 |
| Coarse | TensorRT FP16 | 64.41 / 81.06 / 90.33 |

The TensorRT FP16 rows come from separate runs on the same 1,100 pairs
with the same 500-point spatial budget and eight OpenCV threads.
The evaluation commands above run PyTorch FP32.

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

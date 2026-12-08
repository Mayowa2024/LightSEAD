# LightSEAD

LightSEAD is a single-image keypoint detector with 84,289 learned parameters.
Full and Coarse share the same weights. Coarse reduces the network input to
half resolution and maps detections back to the original image coordinates.

## KITTI 06 tracking demo

![LightSEAD Full and Coarse online tracking in PyTorch FP16 and TensorRT FP16](assets/lightsead_kitti06_tracking.gif)

Each row shows the same consecutive KITTI 06 frames with persistent tracks
from fused forward–backward GPU KLT. The online tracker replenishes below
300 survivors with a 500-point ceiling. PoseLib uses all survivors.
The per-pair overlay reports decoded-frame frontend latency and its reciprocal
in FPS on an RTX 4070 Laptop GPU. The GIF plays at a fixed preview rate.

## Installation

The commands below use a clone and a fresh Python environment on Linux x86-64.
Open a fresh environment for each setup. Use the same `python` for installation,
import checks, and running LightSEAD.

```bash
git clone https://github.com/Mayowa2024/LightSEAD.git
cd LightSEAD
git checkout v0.1.0
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

| Setup | Versions verified |
| --- | --- |
| CPU inference | Python 3.10.12, PyTorch 2.8.0 |
| CUDA online tracking and pose | Python 3.10.12, PyTorch 2.8.0 + CUDA 12.9, Triton 3.4.0, PoseLib 2.0.5, OpenCV 4.10.0 |
| TensorRT export and inference | CUDA setup above, TensorRT 11.0.0.114 (CUDA 12), ONNX 1.21.0, ONNX Runtime 1.22.0 |

The CUDA and TensorRT results were verified on an RTX 4070 Laptop GPU.

The LightSEAD install step also resolves the dependencies of the selected PyTorch wheel.

**CPU inference**

```bash
python -m pip install --no-deps torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
```

**CUDA online tracking**

```bash
python -m pip install --no-deps torch==2.8.0+cu129 --index-url https://download.pytorch.org/whl/cu129
python -m pip install '.[tracking]'
python -c "import torch, triton; assert torch.cuda.is_available(); print(torch.__version__, triton.__version__)"
```

For PoseLib and the KITTI evaluator, also run
`python -m pip install '.[pose]' opencv-python==4.10.0.84`.

**TensorRT export and inference**

Start with the CUDA setup. Install the full CUDA 12 TensorRT package for
engine building and execution.

```bash
python -m pip install '.[export]' onnx==1.21.0 onnxruntime==1.22.0
python -m pip install --extra-index-url https://pypi.nvidia.com tensorrt-cu12==11.0.0.114
python -c "import tensorrt as trt; print(trt.__version__); assert trt.Builder(trt.Logger())"
```

See the [PyTorch wheel commands](https://pytorch.org/get-started/previous-versions/)
and [NVIDIA TensorRT installation guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/install-pip.html)
for platform-specific installation. The [v0.1.0 tag](https://github.com/Mayowa2024/LightSEAD/tree/v0.1.0)
pins the code and weights used to reproduce the KITTI 06 table.

## Run inference

Use Python 3.10 or newer. Install the package directly from GitHub.

```bash
python -m pip install git+https://github.com/Mayowa2024/LightSEAD.git
```

```python
from lightsead import LightSEAD

model = LightSEAD.from_pretrained()
keypoints, scores = model.detect("image.jpg")
```

Detection and visualization accept a local image path or a PIL image.
The weights are bundled. Pass `device="cuda"` to `from_pretrained` to use
a CUDA-enabled PyTorch installation. Pass `mode="coarse"` to `detect` for
half-resolution inference or `spatial_balanced=True` for the 500-point
spatial selector.

To load a different LightSEAD state dictionary, pass a local path.

```python
model = LightSEAD.from_pretrained(
    device="cuda", weights="my_lightsead.pt", mode="coarse", spatial_balanced=True,
)
keypoints, scores = model.detect(image)
```

Detection calls inherit the model settings. Set `max_points` when loading
the model or pass it to `detect` to set a different keypoint budget for one
image. You can also override `mode` and `spatial_balanced` per image.

Save compatible weights with `torch.save(model.state_dict(), "my_lightsead.pt")`.
The inference CLI accepts the same path via `--weights my_lightsead.pt`.

Use `model.detect(image, verbose=True)` to print the input size, keypoint count,
and preprocessing, forward, and selection times. The CLI accepts `--verbose`.
Preprocessing includes converting the PIL image, resizing, and device upload.
Selection includes converting logits to scores and returning the keypoint arrays.
The verbose timer starts after disk loading and image decoding, including for
file paths and lazily opened PIL images. The timings are for a single detection call.

### Command line from a clone

```bash
python -m pip install -r requirements.txt
python infer.py image.jpg --mode full --output keypoints.npz
python infer.py image.jpg --mode coarse --max-points 1000 --output coarse.npz
python infer.py image.jpg --nms-radius 1 --output peaks.npz
```

The CLI uses CUDA when available. Pass `--device cpu` to run on the CPU.
The default score threshold is 0.5. With NMS disabled, all points above
the threshold are returned unless a cap is specified. Local NMS and
spatially balanced NMS default to a 500-point ceiling. Local NMS and
uncapped detection return points in descending score order.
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

### Visualize keypoints

```python
annotated = model.visualize(image, spatial_balanced=True)
annotated.save("lightsead_overlay.png")
```

Pass previously computed coordinates as `model.visualize(image, keypoints)`
to reuse detections. The method returns a PIL image in the original dimensions.

```bash
python infer.py image.jpg --spatial-balanced --save-image lightsead_overlay.png
python infer.py image.jpg --spatial-balanced --show
```

`--show` opens the system image viewer. Both commands also save the keypoint
arrays to the usual NPZ output.

## Online keypoint tracking

Install the CUDA tracking dependencies with `python -m pip install '.[tracking]'`.
The tracker consumes frames in order and keeps the previous GPU pyramid internally.
It accepts uint8 grayscale or RGB NumPy arrays and PIL images. Convert OpenCV BGR
arrays to grayscale or RGB before passing them in.

```python
from lightsead import LightSEADTracker

tracker = LightSEADTracker(mode="coarse", max_points=500)
for frame in frames:
    tracks = tracker.update(frame)
    tracked_ids = tracks.ids[~tracks.is_new]
    matches = tracks.previous_points, tracks.points[~tracks.is_new]
```

Coordinates are in original image pixels. Surviving tracks keep their IDs.
New detections receive fresh IDs and fill available slots when adequately spaced
from existing tracks. The default minimum spacing for new points is 5 px.
Call `reset()` between streams or before changing resolution.
Image-only tracking requires no calibration.

By default, GPU replenishment runs when fewer than 300 tracks survive
(or below the point budget if it is under 300). PoseLib uses all surviving
tracks. Set `replenish_below=None` to refill whenever slots are available,
`gpu_replenishment=False` to select new points on the CPU, or
`pose_max_tracks=250` to fit pose using up to 250 of the longest-lived tracks.
Set `replenish_below_cells` to also replenish when the surviving points
occupy fewer cells in the 16×8 image grid and there are vacant track slots.

To also estimate relative pose, install `python -m pip install '.[pose]'` and
pass `intrinsics=(fx, fy, cx, cy)` for your rectified frames. Then
`tracks.pose` contains the inlier count, rotation and translation direction
from the previous camera frame to the current one when a fit is available.
Translation scale is unspecified.

```python
for i, frame in enumerate(frames):
    tracks = tracker.update(frame)
    if tracks.pose is None:
        continue

    inliers, rotation, translation_direction = tracks.pose
```

The first frame has no previous frame for pose estimation. A later frame
can also return `None` if pose fitting fails.

## Reproduce KITTI 06 pose evaluation

Pass the KITTI Odometry root containing `sequences/06/image_0/`,
`sequences/06/calib.txt`, and `poses/06.txt`. The evaluator runs the online
tracker on all 1,100 consecutive pairs and saves per-pair timing and pose
errors. It reports median and p95 frontend latency and pose AUC using
the maximum of rotation error and sign-folded translation-direction error.

```bash
python -m pip install '.[pose]'
python evaluate_kitti06.py /path/to/KITTI/dataset --mode coarse --output coarse_pt.csv
python evaluate_kitti06.py /path/to/KITTI/dataset --mode full --output full_pt.csv
```

For TensorRT FP16, build the engine on the target machine with the
[export API](#export-the-detector). Use an opt shape of `(145, 480)` for Coarse
or `(290, 960)` for Full. Then pass the engine to the same evaluator.

```bash
python evaluate_kitti06.py /path/to/KITTI/dataset --mode coarse --engine coarse_fp16.plan --output coarse_trt.csv
python evaluate_kitti06.py /path/to/KITTI/dataset --mode full --engine full_fp16.plan --output full_trt.csv
```

### Online tracking results

The README demo uses the stateful `LightSEADTracker` protocol. It reuses
CUDA pyramids, retains up to 500 active tracks, replenishes on the GPU
below 300 survivors, and fits PoseLib to all surviving tracks (1 px,
0.999 confidence). All rows use the same 1,100 consecutive KITTI 06 pairs
on an RTX 4070 Laptop GPU. Timing starts with decoded grayscale frames
and includes tracking, replenishment when triggered, and pose estimation.

| Mode | Detector backend | Frontend median / p95 (ms) | Pose AUC @5° / @10° / @20° (%) |
| --- | --- | ---: | ---: |
| Full | PyTorch FP16 CUDA Graph | 6.69 / 7.95 | 90.66 / 95.33 / 97.67 |
| Full | TensorRT FP16 | 7.62 / 8.93 | 90.64 / 95.32 / 97.66 |
| Coarse | PyTorch FP16 CUDA Graph | 4.69 / 5.92 | 90.47 / 95.23 / 97.62 |
| Coarse | TensorRT FP16 | 4.55 / 5.85 | 90.55 / 95.27 / 97.63 |

## Export the detector

From the installed package, use `model.export()` to export the loaded weights.
Install the optional export dependencies first.

```bash
python -m pip install 'lightsead[export] @ git+https://github.com/Mayowa2024/LightSEAD.git'
```

```python
from lightsead import LightSEAD

model = LightSEAD.from_pretrained()
onnx_path = model.export(format="onnx", imgsz=(480, 640))
engine_path = model.export(
    format="engine", imgsz=(480, 640), half=True, output="lightsead_fp16.plan",
)
```

Building an engine requires TensorRT on the target machine. Exports are
dynamic by default, with a fixed batch size of one. For TensorRT, `imgsz`
sets the profile's optimisation size unless `opt_shape` is given. The default
bounds are half and twice that size on each axis. Set `min_shape`,
`opt_shape`, and `max_shape` to choose explicit bounds. All sizes use
`(height, width)`.

```python
# Fixed engine for a single input size.
model.export(format="engine", half=True, imgsz=(145, 480), dynamic=False)
```

### Run a TensorRT engine

```python
model = LightSEAD.from_engine("lightsead_fp16.plan", spatial_balanced=True)
keypoints, scores = model.detect("image.jpg", imgsz=(384, 640), verbose=True)
```

Use an engine built for your GPU and TensorRT version. A dynamic engine
defaults to its optimisation size for decoded images. Set `imgsz` at load
time or per call to choose another size within the profile. Prepared tensors
use their own shape, with `image_shape` specifying the original frame size.
A fixed engine accepts only its build dimensions. TensorRT uses the selected
size directly for either mode, so choose a smaller size when running Coarse.
Decoded grayscale images use one upload and GPU resizing. The first call at
a size captures the engine forward pass, and the last two sizes can reuse
their captures. Standard inference is used if graph capture is unavailable.


### Export from a clone

Use PyTorch 2.6 or newer for export. The ONNX model takes a fixed-size
`1 × 3 × H × W` RGB float32 tensor in [0, 1] and returns detector logits
at that resolution. Choose the input dimensions after resizing for Full
or Coarse. Preprocessing and keypoint selection are handled by the caller.

```bash
python -m pip install onnx onnxruntime
python export_onnx.py lightsead.onnx --height 480 --width 640
python export_onnx.py lightsead_fp16.onnx --height 480 --width 640 --fp16
python build_tensorrt.py lightsead_fp16.onnx lightsead_fp16.plan \
    --min-shape 240 320 --opt-shape 480 640 --max-shape 960 1280
```

The FP16 graph keeps normalization and I/O in FP32. The engine builder
was verified with NVIDIA TensorRT 11. Build the engine on the target
system.

### Preprocessed tensor input

For a pipeline that already has a normalized RGB tensor on the model device,
pass a float32 tensor of shape `(1, 3, H, W)` at the network input size. Set
`image_shape` to the original frame's `(height, width)` so keypoints remain
in original image coordinates. For PyTorch, match the image path's 960-pixel
long-side limit and optional Coarse half-resolution resize. For TensorRT,
match the exported engine dimensions.

```python
keypoints, scores = model.detect(
    frame_tensor, image_shape=(original_height, original_width), return_tensors=True
)
```

Omit `return_tensors=True` for NumPy output. Spatially balanced selection
reuses a bounded cache of grid geometry for repeated shapes and budgets.
For end-to-end GPU timing, leave `verbose` off and synchronize CUDA before
and after the timed call.

### CUDA detection

`detect()` automatically uses channels-last FP16, fused GroupNorm and ReLU
with FP32 reductions, and CUDA Graph replay on supported NVIDIA GPUs when
Triton is available. Full and Coarse use the same trained weights. The first
call at a new input shape warms and captures its forward pass. Decoded
grayscale images are uploaded as one channel before GPU resizing.

```python
model = LightSEAD.from_pretrained(device="cuda", mode="coarse")
keypoints, scores = model.detect("frame.png", spatial_balanced=True)
```

Use `mode="full"` to keep the full network resolution. Reduced precision can
change scores and keypoints near selection ties. Direct model calls for
training and export retain the model's parameter precision. CPU inference and
the separate TensorRT API use their usual backends.

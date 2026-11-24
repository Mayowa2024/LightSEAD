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

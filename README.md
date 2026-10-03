# SKD: SLAM-Aware Keypoint Detector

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
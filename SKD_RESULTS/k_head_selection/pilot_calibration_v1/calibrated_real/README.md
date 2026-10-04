# External probe of synthetic calibration

The baseline was generated before synthetic calibration. This experiment applies the already-selected synthetic-only parameters unchanged to the same frozen 20 images. No search, real-image tuning, descriptors, resizing, or learned SKD inference occurs.

Parameter source: `outputs/k_probe/calibration/best_parameters.json`

Applied parameters (other OpenCV defaults unchanged):

```json
{
  "fast": {
    "threshold": 5,
    "nonmaxSuppression": true
  },
  "shi_tomasi": {
    "qualityLevel": 0.05,
    "minDistance": 10,
    "blockSize": 7,
    "maxCorners": 1000,
    "useHarrisDetector": false
  },
  "harris": {
    "blockSize": 5,
    "ksize": 5,
    "k": 0.04,
    "response_threshold_fraction": 0.05
  },
  "orb": {
    "nfeatures": 250,
    "fastThreshold": 40
  }
}
```

There are 80 calibrated annotated images and 80 before/after comparisons. Comparison left panels are read directly from existing baseline visualisations. CSVs contain counts, signed count changes, detector means/medians, and manifest-derived domains. Mean percentage change is the arithmetic mean of per-image percentage changes, not the percentage change of the overall mean. Zero-to-zero is 0%; zero-to-positive is undefined (blank CSV / N/A table) and excluded from the mean percentage. The mean_absolute_change field is the mean signed difference as requested, not mean magnitude.

real_20 has no GT keypoint annotations; precision, recall, F1 and localisation error are not computed. Count reductions are density changes and do not establish quality improvements. Source probes, baseline outputs and calibration files are verified unchanged by SHA-256 and modification times. Re-running refuses to overwrite the experiment.

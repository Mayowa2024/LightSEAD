# Synthetic-only detector calibration

120 annotated shape images are split deterministically (seed 42) into 80 calibration and 40 held-out validation images with every family in both splits. All 10 FAST, 75 Shi-Tomasi, 90 Harris, and 20 ORB configurations are searched. Selection uses calibration micro F1 and the composite loss only. Exact ties use grid order. Validation is run only after all four winners are frozen. No real probes or baseline outputs are accessed.

Matching is greedy one-to-one by Euclidean distance within 3 pixels. L = (1-F1) + 0.25*(mean error/3) + 0.25*(FP/image/10). The FP penalty is not clamped. With no matches, error is assigned 3 pixels (normalised penalty 1). Zero-denominator precision/recall/F1 is reported as 0. Circle recall is not meaningful; all circle predictions count as FP. Circle-only localisation is the conservative sentinel, not measured error.

best_parameters.json has detector parameter dictionaries at the top level, plus metadata, calibration_metrics, and validation_metrics. Previews use green predictions, magenta GT, yellow match lines, and metrics text. Source images are never modified or resized.

| Detector | Best Parameters | Cal. Precision | Cal. Recall | Cal. F1 | Val. Precision | Val. Recall | Val. F1 | Loc. Error (px) | FP/Image | Circle FP/Image | Cal. Loss |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FAST | threshold=5, nonmaxSuppression=True | 0.211 | 0.589 | 0.310 | 0.194 | 0.581 | 0.291 | 1.800 | 8.925 | 7.333 | 1.049 |
| Shi-Tomasi | qualityLevel=0.05, minDistance=10, blockSize=7, maxCorners=1000, useHarrisDetector=False | 0.127 | 0.723 | 0.217 | 0.113 | 0.622 | 0.191 | 1.649 | 18.050 | 19.333 | 1.372 |
| Harris | blockSize=5, ksize=5, k=0.04, response_threshold_fraction=0.05 | 0.497 | 0.993 | 0.662 | 0.483 | 0.973 | 0.646 | 1.169 | 3.850 | 7.000 | 0.528 |
| ORB | nfeatures=250, fastThreshold=40 | 0.049 | 0.925 | 0.094 | 0.055 | 0.946 | 0.103 | 0.876 | 60.575 | 41.000 | 2.601 |

| Detector | Triangle F1 | Square F1 | Rectangle F1 | Pentagon F1 | Hexagon F1 | Circle FP/Image |
|---|---|---|---|---|---|---|
| FAST | 0.259 | 0.229 | 0.248 | 0.413 | 0.430 | 7.333 |
| Shi-Tomasi | 0.246 | 0.000 | 0.238 | 0.328 | 0.327 | 19.333 |
| Harris | 0.677 | 0.700 | 0.789 | 0.753 | 0.653 | 7.000 |
| ORB | 0.106 | 0.111 | 0.111 | 0.117 | 0.119 | 41.000 |

| Detector | Rank | Parameters | F1 | Loc. Error | FP/Image | Composite Loss |
|---|---|---|---|---|---|---|
| FAST | 1 | threshold=5, nonmaxSuppression=True | 0.310 | 1.889 | 8.062 | 1.049 |
| FAST | 2 | threshold=10, nonmaxSuppression=True | 0.310 | 1.889 | 8.062 | 1.049 |
| FAST | 3 | threshold=15, nonmaxSuppression=True | 0.310 | 1.889 | 8.062 | 1.049 |
| FAST | 4 | threshold=20, nonmaxSuppression=True | 0.310 | 1.889 | 8.062 | 1.049 |
| FAST | 5 | threshold=25, nonmaxSuppression=True | 0.310 | 1.889 | 8.062 | 1.049 |
| Shi-Tomasi | 1 | qualityLevel=0.05, minDistance=10, blockSize=7, maxCorners=1000, useHarrisDetector=False | 0.217 | 1.650 | 18.050 | 1.372 |
| Shi-Tomasi | 2 | qualityLevel=0.001, minDistance=10, blockSize=7, maxCorners=1000, useHarrisDetector=False | 0.215 | 1.650 | 18.225 | 1.378 |
| Shi-Tomasi | 3 | qualityLevel=0.005, minDistance=10, blockSize=7, maxCorners=1000, useHarrisDetector=False | 0.215 | 1.650 | 18.225 | 1.378 |
| Shi-Tomasi | 4 | qualityLevel=0.01, minDistance=10, blockSize=7, maxCorners=1000, useHarrisDetector=False | 0.215 | 1.650 | 18.225 | 1.378 |
| Shi-Tomasi | 5 | qualityLevel=0.02, minDistance=10, blockSize=7, maxCorners=1000, useHarrisDetector=False | 0.215 | 1.650 | 18.225 | 1.378 |
| Harris | 1 | blockSize=5, ksize=5, k=0.04, response_threshold_fraction=0.05 | 0.662 | 1.174 | 3.675 | 0.528 |
| Harris | 2 | blockSize=5, ksize=5, k=0.05, response_threshold_fraction=0.05 | 0.659 | 1.167 | 3.725 | 0.531 |
| Harris | 3 | blockSize=5, ksize=5, k=0.04, response_threshold_fraction=0.02 | 0.650 | 1.174 | 3.875 | 0.544 |
| Harris | 4 | blockSize=5, ksize=5, k=0.05, response_threshold_fraction=0.02 | 0.644 | 1.167 | 3.987 | 0.553 |
| Harris | 5 | blockSize=5, ksize=5, k=0.04, response_threshold_fraction=0.01 | 0.626 | 1.174 | 4.312 | 0.580 |
| ORB | 1 | nfeatures=250, fastThreshold=40 | 0.094 | 0.788 | 65.138 | 2.601 |
| ORB | 2 | nfeatures=500, fastThreshold=40 | 0.089 | 0.788 | 68.800 | 2.697 |
| ORB | 3 | nfeatures=750, fastThreshold=40 | 0.089 | 0.788 | 68.862 | 2.698 |
| ORB | 4 | nfeatures=1000, fastThreshold=40 | 0.089 | 0.788 | 68.862 | 2.698 |
| ORB | 5 | nfeatures=250, fastThreshold=30 | 0.073 | 0.788 | 85.362 | 3.127 |

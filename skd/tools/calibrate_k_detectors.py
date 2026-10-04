"""Synthetic-only grid calibration; held-out data never selects parameters.

Annotations must specify ``shape`` (or ``shape_family``) and ``corners``
(or ``gt_corners``), as a list of [x, y] coordinates. Smooth negative controls require [].
"""

import csv
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

from skd.tools.k_detector_benchmark import (
    REPOSITORY_ROOT, detect_fast, detect_shi_tomasi, detect_harris, detect_orb,
)

RANDOM_SEED = 42
MATCH_RADIUS = 3.0
FP_NORMALISER = 10.0
F1_LOSS_WEIGHT = 1.0
LOCALISATION_LOSS_WEIGHT = 0.25
FALSE_POSITIVE_LOSS_WEIGHT = 0.25
SHAPES = ("triangle", "square", "rectangle", "pentagon", "hexagon", "circle", "ellipse", "arc")
SMOOTH_SHAPES = ("circle", "ellipse", "arc")
VALIDATION_FRACTION = 0.2
TIE_TOLERANCE = 1e-9
DATA_DIRECTORY = REPOSITORY_ROOT / "data/k_probe/synthetic_shapes"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "outputs/k_probe/calibration"
DETECTORS = dict(fast=detect_fast, shi_tomasi=detect_shi_tomasi,
                 harris=detect_harris, orb=detect_orb)
PARAMETER_GRIDS = {
    "fast": dict(threshold=[5, 10, 15, 20, 25, 30, 35, 40, 50, 60],
                 nonmaxSuppression=[True]),
    "shi_tomasi": dict(qualityLevel=[0.001, 0.005, 0.01, 0.02, 0.05],
                       minDistance=[2, 4, 6, 8, 10], blockSize=[3, 5, 7],
                       maxCorners=[1000], useHarrisDetector=[False]),
    "harris": dict(blockSize=[2, 3, 5], ksize=[3, 5], k=[0.04, 0.05, 0.06],
                   response_threshold_fraction=[0.001, 0.005, 0.01, 0.02, 0.05]),
    "orb": dict(nfeatures=[250, 500, 750, 1000], fastThreshold=[5, 10, 20, 30, 40]),
}


def load_annotation(path):
    with Path(path).open(encoding="utf-8") as stream:
        annotation = json.load(stream)
    shape = annotation.get("shape", annotation.get("shape_family"))
    corners = annotation.get("corners", annotation.get("gt_corners"))
    if shape not in SHAPES or corners is None:
        raise ValueError(f"{path}: expected shape/shape_family and corners/gt_corners")
    points = np.asarray(corners, dtype=np.float64)
    if points.size == 0:
        points = np.empty((0, 2), dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError(f"{path}: corners must be finite [N, 2] [x, y] coordinates")
    expected = dict(triangle=3, square=4, rectangle=4, pentagon=5, hexagon=6, circle=0, ellipse=0, arc=0)
    if len(points) != expected[shape]:
        raise ValueError(f"{path}: expected {expected[shape]} corners for {shape}")
    return shape, points


def load_synthetic_dataset(directory=DATA_DIRECTORY):
    directory = Path(directory)
    if not (directory / "images").is_dir() or not (directory / "annotations").is_dir():
        raise FileNotFoundError(f"Missing synthetic images/annotations directories: {directory}")
    paths = sorted(p for p in (directory / "images").iterdir()
                   if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})
    if not paths or len({p.stem for p in paths}) != len(paths):
        raise ValueError("Expected nonempty synthetic images with unique stems")
    annotation_paths = sorted((directory / "annotations").glob("*.json"))
    if len(annotation_paths) != len(paths) or {p.stem for p in annotation_paths} != {p.stem for p in paths}:
        raise ValueError("Expected one matching JSON annotation per image")
    dataset = []
    for path in paths:
        shape, points = load_annotation(directory / "annotations" / (path.stem + ".json"))
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read synthetic image: {path}")
        height, width = image.shape[:2]
        if ((points < 0).any() or (points[:, 0] >= width).any()
                or (points[:, 1] >= height).any()):
            raise ValueError(f"GT outside image bounds: {path}")
        metadata = json.loads((directory / "annotations" / (path.stem + ".json")).read_text())
        contrast = metadata.get("contrast_difference", abs(metadata["foreground_intensity"]-metadata["background_intensity"]))
        dataset.append(dict(filename=path.name, shape=shape, image=image, gt=points,
                            variation_category=metadata.get("variation_category", "clean"),
                            contrast_bucket=min([15,25,40,60,100,170],key=lambda v:abs(v-contrast)),
                            polarity=metadata.get("polarity", "bright_on_dark")))
    return dataset


def create_split(dataset, seed=RANDOM_SEED):
    """80/20 stratification by shape, then clean/contrast/polarity strata."""
    groups = {shape: sorted([r for r in dataset if r['shape']==shape], key=lambda r:r['filename']) for shape in SHAPES}
    if any(len(g)<2 for g in groups.values()): raise ValueError('Every shape needs both splits')
    target=int(round(len(dataset)*VALIDATION_FRACTION))
    quotas={s:len(g)*VALIDATION_FRACTION for s,g in groups.items()}
    counts={s:int(q) for s,q in quotas.items()}
    for s in sorted(SHAPES,key=lambda s:-(quotas[s]-counts[s]))[:target-sum(counts.values())]: counts[s]+=1
    rng=np.random.default_rng(seed);training=[];validation=[]
    for shape,group in groups.items():
        strata={}
        for item in group:
            key=(item['variation_category'],item['contrast_bucket'],item['polarity'])
            strata.setdefault(key,[]).append(item)
        keys=sorted(strata)
        allocations={k:int(len(strata[k])*VALIDATION_FRACTION) for k in keys}
        remaining=counts[shape]-sum(allocations.values())
        for k in sorted(keys,key=lambda k:-(len(strata[k])*VALIDATION_FRACTION-allocations[k]))[:remaining]: allocations[k]+=1
        for key in keys:
            items=strata[key];order=rng.permutation(len(items));n=allocations[key]
            validation.extend(items[i] for i in order[:n]);training.extend(items[i] for i in order[n:])
    return sorted(training,key=lambda r:r['filename']),sorted(validation,key=lambda r:r['filename'])


BASELINE_PARAMETERS = {
    'fast':dict(threshold=10,nonmaxSuppression=True),
    'shi_tomasi':dict(qualityLevel=.01,minDistance=4,blockSize=3,maxCorners=1000,useHarrisDetector=False),
    'harris':dict(blockSize=2,ksize=3,k=.04,response_threshold_fraction=.01),
    'orb':dict(nfeatures=1000,fastThreshold=20),
}


def baseline_distance(detector, row):
    """Squared distance normalised by each searched parameter's range."""
    distance=0.
    for key,values in PARAMETER_GRIDS[detector].items():
        span=max(values)-min(values)
        if span: distance+=((float(row[key])-float(BASELINE_PARAMETERS[detector][key]))/span)**2
    return distance


def rank_configurations(detector, rows):
    """Anchored tolerance groups avoid non-transitive fuzzy comparisons."""
    criteria=[('composite_loss',1),('false_positives_per_image',1),('f1',-1),('mean_localisation_error',1)]
    def rank(group,level):
        if level==len(criteria):
            return sorted(group,key=lambda r:(baseline_distance(detector,r),json.dumps({k:r[k] for k in PARAMETER_GRIDS[detector]},sort_keys=True)))
        key,sign=criteria[level];ordered=sorted(group,key=lambda r:sign*r[key]);result=[];i=0
        while i<len(ordered):
            j=i+1;anchor=sign*ordered[i][key]
            while j<len(ordered) and sign*ordered[j][key]-anchor<=TIE_TOLERANCE:j+=1
            result.extend(rank(ordered[i:j],level+1));i=j
        return result
    return rank(rows,0)


def match_points(predictions, ground_truth, radius=MATCH_RADIUS):
    """Greedily accept nearest candidate pairs within radius, without reuse.

    Returns (prediction_index, GT_index, distance) tuples, ordered by distance.
    Only a prediction-by-GT matrix is allocated, never a prediction-squared one.
    """
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Matching radius must be finite and positive")
    predictions = np.asarray(predictions, dtype=np.float64).reshape(-1, 2)
    ground_truth = np.asarray(ground_truth, dtype=np.float64).reshape(-1, 2)
    distances = np.linalg.norm(predictions[:, None, :] - ground_truth[None, :, :], axis=2)
    p_indices, g_indices = np.where(distances <= radius)
    candidates = sorted((float(distances[p, g]), int(p), int(g)) for p, g in zip(p_indices, g_indices))
    used_p, used_g, matches = set(), set(), []
    for distance, p, g in candidates:
        if p not in used_p and g not in used_g:
            matches.append((p, g, distance))
            used_p.add(p)
            used_g.add(g)
    return matches


def compute_composite_loss(metrics, fp_normaliser=FP_NORMALISER):
    if not np.isfinite(fp_normaliser) or fp_normaliser <= 0:
        raise ValueError("FP normaliser must be finite and positive")
    # Unclamped linear FP penalty avoids hiding large numbers of false positives.
    return (F1_LOSS_WEIGHT * (1 - metrics["f1"])
            + LOCALISATION_LOSS_WEIGHT * metrics["normalised_localisation_error"]
            + FALSE_POSITIVE_LOSS_WEIGHT * metrics["false_positives_per_image"] / fp_normaliser)


def compute_metrics(records, radius=MATCH_RADIUS):
    """Micro-average counts; undefined recall is zero (including circle-only sets).

    If there are no TPs, report radius pixels / normalised error 1 as a
    conservative finite localisation penalty, rather than pretending error is 0.
    """
    tp = sum(r["tp"] for r in records)
    fp = sum(r["fp"] for r in records)
    fn = sum(r["fn"] for r in records)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    localisation = sum(r["error_sum"] for r in records) / tp if tp else radius
    circles = [r for r in records if r["shape"] == "circle"]
    smooth = [r for r in records if r["shape"] in SMOOTH_SHAPES]
    metrics = dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1,
                   mean_localisation_error=localisation,
                   normalised_localisation_error=localisation / radius,
                   false_positives_per_image=fp / len(records) if records else 0.0,
                   circle_false_positives_per_image=(sum(r["fp"] for r in circles) / len(circles) if circles else 0.0))
    metrics["smooth_negative_false_positives_per_image"] = sum(r["fp"] for r in smooth)/len(smooth) if smooth else 0.0
    metrics["composite_loss"] = compute_composite_loss(metrics)
    if not all(np.isfinite(value) for value in metrics.values()):
        raise ValueError("Non-finite evaluation metrics")
    return metrics


def evaluate_configuration(detector, parameters, dataset):
    records = []
    for item in dataset:
        predictions = DETECTORS[detector](item["image"], parameters)
        matches = match_points(predictions, item["gt"])
        tp = len(matches)
        records.append(dict(shape=item["shape"], tp=tp, fp=len(predictions) - tp,
                            fn=len(item["gt"]) - tp,
                            error_sum=sum(m[2] for m in matches)))
    return compute_metrics(records), records


def generate_parameter_grid(detector):
    grid = PARAMETER_GRIDS[detector]
    return [dict(zip(grid, values)) for values in itertools.product(*grid.values())]


def save_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_grid_search(detector, training, output_directory=OUTPUT_DIRECTORY):
    rows = []
    for index, parameters in enumerate(generate_parameter_grid(detector), 1):
        try:
            metrics, _ = evaluate_configuration(detector, parameters, training)
        except Exception as error:
            # Fail loudly with configuration context; never silently skip failures.
            raise RuntimeError(f"{detector} configuration failed: {parameters}") from error
        rows.append(dict(detector=detector, **parameters, **metrics))
        if index % 10 == 0:
            print(f"  {detector}: {index}/{len(generate_parameter_grid(detector))}", flush=True)
    rows = rank_configurations(detector, rows)
    save_csv(Path(output_directory) / f"{detector}_grid_results.csv", rows)
    keys = PARAMETER_GRIDS[detector]
    return {key: rows[0][key] for key in keys}, {key: rows[0][key] for key in metrics}


def save_preview(item, detector, parameters, output_path):
    image = item["image"].copy()
    predictions = DETECTORS[detector](image, parameters)
    matches = match_points(predictions, item["gt"])
    tp = len(matches)
    metrics = compute_metrics([dict(shape=item["shape"], tp=tp,
                                   fp=len(predictions) - tp, fn=len(item["gt"]) - tp,
                                   error_sum=sum(m[2] for m in matches))])
    for p, g, _ in matches:
        cv2.line(image, tuple(np.rint(predictions[p]).astype(int)),
                 tuple(np.rint(item["gt"][g]).astype(int)), (0, 255, 255), 1)
    for point in predictions:
        cv2.circle(image, tuple(np.rint(point).astype(int)), 3, (0, 255, 0), 1)
    for point in item["gt"]:
        cv2.circle(image, tuple(np.rint(point).astype(int)), 5, (255, 0, 255), 1)
    lines = [f"{detector} | {item['shape']}",
             f"TP {tp} FP {metrics['fp']} FN {metrics['fn']}",
             f"F1 {metrics['f1']:.3f} error {metrics['mean_localisation_error']:.2f}px"]
    # Put labels in a separate header so small shape images remain unobscured.
    image = cv2.copyMakeBorder(image, 70, 0, 0, max(0, 360 - image.shape[1]),
                               cv2.BORDER_CONSTANT, value=(0, 0, 0))
    for index, text in enumerate(lines):
        for color, width in [((0, 0, 0), 3), ((255, 255, 255), 1)]:
            cv2.putText(image, text, (5, 20 + 20 * index), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, color, width, cv2.LINE_AA)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Cannot save preview {path}")


def format_results_tables(result, shape_rows, output_directory):
    """Display rounded metrics while keeping CSV/JSON values at full precision."""
    names = dict(fast="FAST", shi_tomasi="Shi-Tomasi", harris="Harris", orb="ORB")
    def parameters(values):
        return ", ".join(f"{key}={value}" for key, value in values.items())
    def table(headers, rows):
        return "\n".join(["| " + " | ".join(headers) + " |",
                           "|" + "|".join("---" for _ in headers) + "|"]
                          + ["| " + " | ".join(row) + " |" for row in rows])
    main_rows = []
    for detector in DETECTORS:
        cal = result["calibration_metrics"][detector]
        val = result["validation_metrics"][detector]
        values = [cal["precision"], cal["recall"], cal["f1"], val["precision"],
                  val["recall"], val["f1"], val["mean_localisation_error"],
                  val["false_positives_per_image"], val["smooth_negative_false_positives_per_image"],
                  cal["composite_loss"]]
        main_rows.append([names[detector], parameters(result[detector])]
                         + [f"{value:.3f}" for value in values])
    sections = [table(["Detector", "Best Parameters", "Cal. Precision", "Cal. Recall", "Cal. F1",
                       "Val. Precision", "Val. Recall", "Val. F1", "Loc. Error (px)",
                       "FP/Image", "Smooth-Negative FP/Image", "Composite Loss"], main_rows)]
    shape_index = {(r["detector"], r["shape"]): r for r in shape_rows}
    sections.append(table(["Detector", "Triangle F1", "Square F1", "Rectangle F1",
                           "Pentagon F1", "Hexagon F1", "Circle FP/Image", "Ellipse FP/Image", "Arc FP/Image"], [
        [names[d]] + [f"{shape_index[d, s]['f1']:.3f}" for s in SHAPES[:5]]
        + [f"{shape_index[d, s]['false_positives_per_image']:.3f}" for s in SMOOTH_SHAPES]
        for d in DETECTORS]))
    top_rows = []
    for detector in DETECTORS:
        with (Path(output_directory) / f"{detector}_grid_results.csv").open() as stream:
            rows = list(csv.DictReader(stream))[:5]
        for rank, row in enumerate(rows, 1):
            top_rows.append([names[detector], str(rank),
                             parameters({key: row[key] for key in PARAMETER_GRIDS[detector]})]
                            + [f"{float(row[key]):.3f}" for key in
                               ["f1", "mean_localisation_error", "false_positives_per_image", "composite_loss"]])
    sections.append(table(["Detector", "Rank", "Parameters", "F1", "Loc. Error",
                           "FP/Image", "Composite Loss"], top_rows))
    pilot_path = REPOSITORY_ROOT / "outputs/k_probe/archive/pilot_calibration_v1/calibration/best_parameters.json"
    if pilot_path.exists():
        pilot = json.loads(pilot_path.read_text())
        comparison_rows = []
        for detector in DETECTORS:
            pv=pilot["validation_metrics"][detector]; ev=result["validation_metrics"][detector]
            comparison_rows.append([names[detector], parameters(pilot[detector]), parameters(result[detector]),
                                    f"{pv['f1']:.3f}",f"{ev['f1']:.3f}",
                                    f"{pv['false_positives_per_image']:.3f}",f"{ev['false_positives_per_image']:.3f}"])
        sections.append(table(["Detector","Pilot Best Params","Expanded Best Params","Pilot Val F1",
                               "Expanded Val F1","Pilot FP/Image","Expanded FP/Image"], comparison_rows))
    return "\n\n".join(sections) + "\n"


def main():
    cv2.setNumThreads(2)
    dataset = load_synthetic_dataset()
    training, validation = create_split(dataset)
    assert len(validation) == round(len(dataset)*VALIDATION_FRACTION)
    assert len(training)+len(validation)==len(dataset)
    assert {r["filename"] for r in training}.isdisjoint(r["filename"] for r in validation)
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    save_csv(OUTPUT_DIRECTORY / "synthetic_split.csv", [
        dict(filename=r["filename"], shape=r["shape"], split=split)
        for split, items in [("calibration", training), ("validation", validation)] for r in items
    ])
    print(f"Synthetic-only calibration: {len(training)} calibration / {len(validation)} validation, seed 42", flush=True)
    best, calibration_metrics = {}, {}
    # Complete ALL parameter selection before any held-out evaluation.
    for detector in DETECTORS:
        print(f"Searching {detector}: {len(generate_parameter_grid(detector))} configurations", flush=True)
        best[detector], calibration_metrics[detector] = run_grid_search(detector, training)
    # Write the selected parameters first: validation cannot influence selection.
    result = dict(best)
    result["metadata"] = dict(seed=RANDOM_SEED, match_radius=MATCH_RADIUS,
                              fp_normaliser=FP_NORMALISER,
                              selection_split="calibration", calibration_images=len(training), validation_images=len(validation), tie_tolerance=TIE_TOLERANCE,
                              opencv_version=cv2.__version__, numpy_version=np.__version__)
    result["calibration_metrics"] = calibration_metrics
    parameters_path = OUTPUT_DIRECTORY / "best_parameters.json"
    parameters_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    validation_rows, shape_rows, validation_metrics = [], [], {}
    for detector, parameters in best.items():
        metrics, records = evaluate_configuration(detector, parameters, validation)
        validation_metrics[detector] = metrics
        validation_rows.append(dict(detector=detector, **metrics))
        for shape in SHAPES:
            shape_rows.append(dict(detector=detector, shape=shape,
                                   **compute_metrics([r for r in records if r["shape"] == shape])))
            item = next(r for r in validation if r["shape"] == shape)
            save_preview(item, detector, parameters,
                         OUTPUT_DIRECTORY / "previews" / "expanded" / detector / (Path(item["filename"]).stem + ".png"))
        print(f"\n{detector.upper()}\nbest params: {parameters}\n"
              f"calibration F1: {calibration_metrics[detector]['f1']:.4f}\n"
              f"validation F1: {metrics['f1']:.4f}\n"
              f"validation localisation error: {metrics['mean_localisation_error']:.4f}px\n"
              f"validation FP/image: {metrics['false_positives_per_image']:.4f}\n"
              f"circle FP/image: {metrics['circle_false_positives_per_image']:.4f}", flush=True)
    result["validation_metrics"] = validation_metrics
    parameters_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    save_csv(OUTPUT_DIRECTORY / "synthetic_validation_results.csv", validation_rows)
    save_csv(OUTPUT_DIRECTORY / "per_shape_validation_results.csv", shape_rows)
    (OUTPUT_DIRECTORY / "README.md").write_text(
        "# Synthetic-only detector calibration\n\n"
        f"{len(dataset)} annotated shape images are split deterministically (seed 42) into {len(training)} calibration "
        f"and {len(validation)} held-out validation images stratified by shape and clean/contrast/polarity strata. "
        "All 10 FAST, 75 Shi-Tomasi, 90 Harris, and 20 ORB configurations are searched. "
        "Selection uses calibration micro F1 and the composite loss only. Effective ties (1e-9) prefer lower FP/image, higher F1, lower localisation error, then smaller baseline distance (squared parameter differences normalised by grid ranges). Tolerance groups are anchored at their best value to avoid non-transitive fuzzy comparisons. "
        "Validation is run only after all four winners are frozen. No real probes or baseline outputs are accessed.\n\n"
        "Matching is greedy one-to-one by Euclidean distance within 3 pixels. "
        "L = (1-F1) + 0.25*(mean error/3) + 0.25*(FP/image/10). "
        "The FP penalty is not clamped. With no matches, error is assigned 3 pixels "
        "(normalised penalty 1). Zero-denominator precision/recall/F1 is reported as 0. "
        "Circle recall is not meaningful; all circle predictions count as FP. "
        "Circle-only localisation is the conservative sentinel, not measured error.\n\n"
        "best_parameters.json has detector parameter dictionaries at the top level, "
        "plus metadata, calibration_metrics, and validation_metrics. "
        "Previews use green predictions, magenta GT, yellow match lines, and metrics text. "
        "Source images are never modified or resized. Fresh expanded validation previews are in previews/expanded/. "
        "Preserved earlier previews are pilot artifacts. The pilot archive is outputs/k_probe/archive/pilot_calibration_v1/. "
        "Existing calibrated_real outputs still describe the pilot transfer; expanded real transfer has not been rerun. "
        "Pilot and expanded validation scores use different image populations and are not a paired improvement estimate.\n"
    )
    print(f"\nSaved calibration outputs: {OUTPUT_DIRECTORY}")
    report = format_results_tables(result, shape_rows, OUTPUT_DIRECTORY)
    (OUTPUT_DIRECTORY / "results_tables.md").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()

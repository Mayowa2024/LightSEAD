"""External real-image probe of frozen synthetic-selected parameters; no tuning."""

import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from skd.tools.k_detector_benchmark import (
    REPOSITORY_ROOT, PROBE_DIRECTORY, detect_fast, detect_shi_tomasi,
    detect_harris, detect_orb, save_visualisation,
)

BASELINE_DIRECTORY = REPOSITORY_ROOT / "outputs/k_probe/baseline"
PARAMETERS_PATH = REPOSITORY_ROOT / "outputs/k_probe/calibration/best_parameters.json"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "outputs/k_probe/calibrated_real"
DETECTORS = dict(fast=detect_fast, shi_tomasi=detect_shi_tomasi,
                 harris=detect_harris, orb=detect_orb)
NAMES = dict(fast="FAST", shi_tomasi="Shi-Tomasi", harris="Harris", orb="ORB")


def snapshot_files(roots):
    return {str(p): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
            for root in roots for p in Path(root).rglob('*') if p.is_file()}


def load_baseline_counts(path, images):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['image', 'detector', 'num_keypoints']:
            raise ValueError('Unexpected baseline CSV columns')
        rows = list(reader)
    expected = {(p.name, d) for p in images for d in DETECTORS}
    keys = [(r['image'], r['detector']) for r in rows]
    if len(rows) != 80 or set(keys) != expected or len(set(keys)) != 80:
        raise ValueError('Baseline must cover the exact 20 images and four detectors once each')
    counts = {key: int(row['num_keypoints']) for key, row in zip(keys, rows)}
    if any(count < 0 for count in counts.values()):
        raise ValueError('Negative baseline count')
    return counts


def save_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare_counts(image, detector, before, after):
    change = after - before
    # 0 -> 0 has zero change; 0 -> positive has undefined percentage (blank CSV).
    percentage = 100 * change / before if before else (0.0 if after == 0 else None)
    return dict(image=image, detector=detector, baseline_num_keypoints=before,
                calibrated_num_keypoints=after, absolute_change=change, percent_change=percentage)


def summarise_detector(detector, rows):
    subset = [r for r in rows if r['detector'] == detector]
    before = [r['baseline_num_keypoints'] for r in subset]
    after = [r['calibrated_num_keypoints'] for r in subset]
    percentages = [r['percent_change'] for r in subset if r['percent_change'] is not None]
    return dict(detector=detector, baseline_mean_keypoints=float(np.mean(before)),
                calibrated_mean_keypoints=float(np.mean(after)),
                mean_absolute_change=float(np.mean([r['absolute_change'] for r in subset])),
                mean_percent_change=float(np.mean(percentages)) if percentages else None,
                baseline_median_keypoints=float(np.median(before)),
                calibrated_median_keypoints=float(np.median(after)),
                num_images_increased=sum(a > b for a, b in zip(after, before)),
                num_images_decreased=sum(a < b for a, b in zip(after, before)),
                num_images_unchanged=sum(a == b for a, b in zip(after, before)))


def save_comparison(before_path, after_path, detector, before_count, after_count, path):
    before = cv2.imread(str(before_path), cv2.IMREAD_COLOR)
    after = cv2.imread(str(after_path), cv2.IMREAD_COLOR)
    if before is None or after is None or before.shape != after.shape:
        raise ValueError(f'Unreadable or mismatched comparison images: {before_path}, {after_path}')
    height, width = before.shape[:2]
    canvas = np.zeros((height + 65, width * 2, 3), np.uint8)
    canvas[65:, :width] = before
    canvas[65:, width:] = after
    for offset, title, count in [(0, 'BEFORE', before_count),
                                  (width, 'AFTER SYNTHETIC CALIBRATION', after_count)]:
        cv2.putText(canvas, title, (offset + 10, 23), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f'{NAMES[detector]} | {count} keypoints',
                    (offset + 10, 49), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 98]):
        raise OSError(f'Cannot save comparison: {path}')


def summarise_domains(rows, manifest_path):
    if not manifest_path.exists():
        return []
    with manifest_path.open(newline='', encoding='utf-8') as stream:
        manifest = list(csv.DictReader(stream))
    domains = {r['filename']: r['dataset'] for r in manifest}
    if len(domains) != 20 or set(domains) != {r['image'] for r in rows}:
        raise ValueError('Manifest must cover the exact 20 probe images')
    results = []
    for domain in sorted(set(domains.values())):
        for detector in DETECTORS:
            subset = [r for r in rows if r['detector'] == detector and domains[r['image']] == domain]
            results.append(dict(domain=domain, detector=detector, num_images=len(subset),
                                baseline_mean_keypoints=float(np.mean([r['baseline_num_keypoints'] for r in subset])),
                                calibrated_mean_keypoints=float(np.mean([r['calibrated_num_keypoints'] for r in subset])),
                                mean_change=float(np.mean([r['absolute_change'] for r in subset]))))
    return results


def format_tables(summary, comparisons, domains):
    def number(value):
        return 'N/A' if value is None else f'{value:.3f}'
    def table(headers, rows):
        return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                          '|' + '|'.join('---' for _ in headers) + '|']
                         + ['| ' + ' | '.join(row) + ' |' for row in rows])
    sections = [table(['Detector', 'Baseline Mean KP', 'Calibrated Mean KP', 'Mean Change',
                       'Mean % Change', 'Images Increased', 'Images Decreased', 'Images Unchanged'], [
        [NAMES[r['detector']]] + [number(r[k]) for k in ['baseline_mean_keypoints',
          'calibrated_mean_keypoints', 'mean_absolute_change', 'mean_percent_change']]
        + [str(r[k]) for k in ['num_images_increased', 'num_images_decreased', 'num_images_unchanged']]
        for r in summary])]
    sections.append(table(['Image', 'Detector', 'Baseline KP', 'Calibrated KP', 'Change', '% Change'], [
        [r['image'], NAMES[r['detector']], str(r['baseline_num_keypoints']),
         str(r['calibrated_num_keypoints']), str(r['absolute_change']), number(r['percent_change'])]
        for r in comparisons]))
    index = {(r['image'], r['detector']): r for r in comparisons}
    sections.append(table(['Image', 'FAST Before', 'FAST After', 'Shi Before', 'Shi After',
                           'Harris Before', 'Harris After', 'ORB Before', 'ORB After'], [
        [image] + [str(index[image, d][key]) for d in DETECTORS
                    for key in ['baseline_num_keypoints', 'calibrated_num_keypoints']]
        for image in sorted({r['image'] for r in comparisons})]))
    if domains:
        sections.append(table(['Domain', 'Detector', 'N Images', 'Baseline Mean KP',
                               'Calibrated Mean KP', 'Mean Change'], [
            [r['domain'], NAMES[r['detector']], str(r['num_images'])]
            + [number(r[k]) for k in ['baseline_mean_keypoints', 'calibrated_mean_keypoints', 'mean_change']]
            for r in domains]))
    return '\n\n'.join(sections) + '\n'


def main():
    images = sorted(PROBE_DIRECTORY.glob('*.jpg'))
    if len(images) != 20:
        raise ValueError(f'Expected 20 JPG probes; found {len(images)}')
    protected_roots = [PROBE_DIRECTORY, BASELINE_DIRECTORY, PARAMETERS_PATH.parent]
    protected = snapshot_files(protected_roots)
    parameters_document = json.loads(PARAMETERS_PATH.read_text())
    parameters = {d: parameters_document[d] for d in DETECTORS}
    if any(not isinstance(p, dict) or not p for p in parameters.values()):
        raise ValueError('Missing selected detector parameter dictionaries')
    baseline = load_baseline_counts(BASELINE_DIRECTORY / 'detector_counts.csv', images)
    if OUTPUT_DIRECTORY.exists():
        raise FileExistsError(f'Refusing to overwrite existing external probe results: {OUTPUT_DIRECTORY}')
    OUTPUT_DIRECTORY.mkdir(parents=True)
    (OUTPUT_DIRECTORY / 'comparisons').mkdir()
    counts, comparisons = [], []
    for index, path in enumerate(images, 1):
        print(f'[{index:02}/20] {path.name}', flush=True)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Cannot load image: {path}')
        for detector, detect in DETECTORS.items():
            points = detect(image, parameters[detector])
            count = len(points)
            counts.append(dict(image=path.name, detector=detector, num_keypoints=count))
            comparison = compare_counts(path.name, detector, baseline[path.name, detector], count)
            comparisons.append(comparison)
            destination = OUTPUT_DIRECTORY / detector / path.name
            save_visualisation(image, points, detector, destination)
            save_comparison(BASELINE_DIRECTORY / detector / path.name, destination, detector,
                            baseline[path.name, detector], count,
                            OUTPUT_DIRECTORY / 'comparisons' / f'{detector}__{path.name}')
    summary = [summarise_detector(d, comparisons) for d in DETECTORS]
    domains = summarise_domains(comparisons, PROBE_DIRECTORY / 'manifest.csv')
    save_csv(OUTPUT_DIRECTORY / 'calibrated_counts.csv', counts)
    save_csv(OUTPUT_DIRECTORY / 'baseline_vs_calibrated.csv', comparisons)
    save_csv(OUTPUT_DIRECTORY / 'summary_by_detector.csv', summary)
    if domains:
        save_csv(OUTPUT_DIRECTORY / 'summary_by_domain.csv', domains)
    report = format_tables(summary, comparisons, domains)
    (OUTPUT_DIRECTORY / 'results_tables.md').write_text(report)
    (OUTPUT_DIRECTORY / 'README.md').write_text(
        '# External probe of synthetic calibration\n\n'
        'The baseline was generated before synthetic calibration. This experiment applies the '
        'already-selected synthetic-only parameters unchanged to the same frozen 20 images. '
        'No search, real-image tuning, descriptors, resizing, or learned SKD inference occurs.\n\n'
        f'Parameter source: `{PARAMETERS_PATH.relative_to(REPOSITORY_ROOT)}`\n\n'
        'Applied parameters (other OpenCV defaults unchanged):\n\n```json\n'
        + json.dumps(parameters, indent=2) + '\n```\n\n'
        'There are 80 calibrated annotated images and 80 before/after comparisons. '
        'Comparison left panels are read directly from existing baseline visualisations. '
        'CSVs contain counts, signed count changes, detector means/medians, and manifest-derived domains. '
        'Mean percentage change is the arithmetic mean of per-image percentage changes, '
        'not the percentage change of the overall mean. Zero-to-zero is 0%; zero-to-positive '
        'is undefined (blank CSV / N/A table) and excluded from the mean percentage. '
        'The mean_absolute_change field is the mean signed difference as requested, not mean magnitude.\n\n'
        'real_20 has no GT keypoint annotations; precision, recall, F1 and localisation error '
        'are not computed. Count reductions are density changes and do not establish quality improvements. '
        'Source probes, baseline outputs and calibration files are verified unchanged by SHA-256 '
        'and modification times. Re-running refuses to overwrite the experiment.\n'
    )
    if protected != snapshot_files(protected_roots):
        raise RuntimeError('Protected input files changed during evaluation')
    print('\n' + report)
    print('Verified 20 inputs, 80 calibrated outputs, 80 comparisons; protected inputs unchanged.')


if __name__ == '__main__':
    main()

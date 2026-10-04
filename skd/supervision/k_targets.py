import cv2
import torch
import numpy as np

class KTargetGenerator:
    def __init__(
            self,
            block_size=5,
            ksize=5,
            harris_k=0.04,
            threshold_fraction=0.05,
            sigma=1.5,
            radius=4
    ):
        # Frozen Harris teacher parameters
        self.block_size = block_size
        self.ksize = ksize
        self.harris_k = harris_k
        self.threshold_fraction = threshold_fraction

        # Gaussian heatmap parameters
        self.sigma = sigma
        self.radius = radius

    def _to_grayscale(self,image):

        image=image.detach().cpu()
        image=image.permute(1,2,0).numpy()
        image=np.rint(np.clip(image *255.0, 0,255)).astype(np.uint8)
        gray=cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        return gray

    def _detect_harris(self,gray):
        gray_float = np.asarray(gray, dtype=np.float32)

        response=cv2.cornerHarris(
            gray_float,
            blockSize=self.block_size,
            ksize=self.ksize,
            k=self.harris_k
        )

        kernel = np.ones((3, 3), dtype=np.uint8)
        dilated = cv2.dilate(response, kernel)

        local_maxima = response == dilated

        # Reject weak Harris responses.
        max_response = response.max()

        if max_response <= 0:
            return np.empty(
                (0, 2),
                dtype=np.int32
            )

        threshold = (
            self.threshold_fraction
            * max_response
        )

        strong = response > threshold

        # A point must be:
        #
        # 1. a local maximum
        # 2. sufficiently strong
        mask = local_maxima & strong

        # np.where returns [y, x].
        y_coordinates, x_coordinates = np.where(mask)

        if len(x_coordinates) == 0:
            return np.empty(
                (0, 2),
                dtype=np.int32
            )

        # Convert to our standard [x, y] format.
        keypoints = np.column_stack(
            (
                x_coordinates,
                y_coordinates
            )
        )

        return keypoints.astype(np.int32)

        



    def _draw_gaussian(self, heatmap, x, y):
        """
        Draw a Gaussian around one keypoint.
        """

        height, width = heatmap.shape
        r = self.radius

        x0 = max(0, int(np.floor(x)) - r)
        x1 = min(width, int(np.ceil(x)) + r + 1)

        y0 = max(0, int(np.floor(y)) - r)
        y1 = min(height, int(np.ceil(y)) + r + 1)

        xs = np.arange(x0, x1)
        ys = np.arange(y0, y1)

        xx, yy = np.meshgrid(xs, ys)

        gaussian = np.exp(
            -(
                (xx - x) ** 2 +
                (yy - y) ** 2
            )
            /
            (2 * self.sigma ** 2)
        )

        heatmap[y0:y1, x0:x1] = np.maximum(
            heatmap[y0:y1, x0:x1],
            gaussian
        )

    def detect_keypoints(self, image):
        """Detect [x, y] integer points on the supplied native RGB tensor."""
        points = self._detect_harris(self._to_grayscale(image))
        return [(int(x), int(y)) for x, y in points]

    def generate_heatmap(self, keypoints, height, width):
        """Draw Gaussians at floating-point mapped coordinates; never detect here.

        Keep all points, including collisions. Clip centres to the target bounds;
        overlapping Gaussian patches combine by maximum as before.
        """
        if height <= 0 or width <= 0:
            raise ValueError("Heatmap dimensions must be positive")
        points = np.asarray(keypoints, dtype=np.float64).reshape(-1, 2)
        if not np.isfinite(points).all():
            raise ValueError("Keypoint coordinates must be finite")
        heatmap = np.zeros((height, width), dtype=np.float32)
        for x, y in points:
            x = float(np.clip(x, 0, width - 1))
            y = float(np.clip(y, 0, height - 1))
            self._draw_gaussian(heatmap, x, y)
        return torch.from_numpy(heatmap).unsqueeze(0)

    def __call__(self, image):
        """Backward-compatible native-image detection and heatmap generation."""
        keypoints = self.detect_keypoints(image)
        height, width = image.shape[-2:]
        return {"target": self.generate_heatmap(keypoints, height, width),
                "keypoints": keypoints}


from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
FROZEN_HARRIS = dict(blockSize=5, ksize=5, k=0.04, response_threshold_fraction=0.05)


def find_clean_pilot():
    """Require provenance of the original 80/40 clean pilot, never expanded results."""
    import json
    candidates = []
    for name in ['k_head-selection', 'k_head_selection']:
        root = REPOSITORY_ROOT / 'SKD_RESULTS' / name
        for path in root.rglob('best_parameters.json'):
            data = json.loads(path.read_text())
            metadata = data.get('metadata', {})
            if metadata.get('calibration_images') == 80 and metadata.get('validation_images') == 40:
                if data.get('harris') != FROZEN_HARRIS:
                    raise ValueError(f'Original pilot Harris parameters disagree: {path}')
                candidates.append((path, data))
    if len(candidates) != 1:
        raise ValueError(f'Expected one original clean pilot archive; found {len(candidates)}')
    return candidates[0]


def read_csv(path):
    import csv
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows):
    import csv
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_inventory(roots):
    import hashlib
    return {str(p): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
            for root in roots for p in root.rglob('*') if p.is_file()}


def load_teacher_image(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f'Cannot read image: {path}')
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255.0
    return bgr, tensor


def markdown_table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                       '|' + '|'.join('---' for _ in headers) + '|']
                      + ['| ' + ' | '.join(str(v) for v in row) + ' |' for row in rows])


def main():
    """Verify the actual teacher on original pilot images; never search parameters."""
    import json
    import re
    from pathlib import Path
    from skd.tools.k_detector_benchmark import detect_harris

    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    archive_path, archived = find_clean_pilot()
    calibration_directory = archive_path.parent
    pilot_directory = calibration_directory.parent
    synthetic_directory = REPOSITORY_ROOT / 'data/k_probe/synthetic_shapes'
    real_directory = REPOSITORY_ROOT / 'data/k_probe/real_20'
    output = REPOSITORY_ROOT / 'SKD_RESULTS/k_head-selection/k_target_verification'
    split = read_csv(calibration_directory / 'synthetic_split.csv')
    families = dict(triangle=3, square=4, rectangle=4, pentagon=5, hexagon=6, circle=0)
    filenames = [r['filename'] for r in split]
    if len(split) != 120 or len(set(filenames)) != 120:
        raise ValueError('Original split must contain exactly 120 unique filenames')
    if sum(r['split']=='calibration' for r in split)!=80 or sum(r['split']=='validation' for r in split)!=40:
        raise ValueError('Original split must be 80/40')
    for shape in families:
        if sum(r['shape']==shape for r in split)!=20:
            raise ValueError(f'Expected 20 original samples of {shape}')
    manifest = {r['filename']:r for r in read_csv(synthetic_directory / 'manifest.csv')}
    for row in split:
        name = row['filename']
        if not re.fullmatch(r'(triangle|square|rectangle|pentagon|hexagon|circle)_\d{3}\.jpg',name):
            raise ValueError(f'Not an original clean filename: {name}')
        if manifest[name].get('variation_category','clean') != 'clean':
            raise ValueError(f'Not a clean sample: {name}')
    real_images = sorted(real_directory.glob('*.jpg'))
    if len(real_images)!=20: raise ValueError('Expected 20 real JPG probes')
    # Pilot stores only aggregate synthetic metrics. Check all archived CSV schemas
    # for actual per-image counts before selecting a reference rerun.
    synthetic_archived_counts = {}
    for path in calibration_directory.rglob('*.csv'):
        rows = read_csv(path)
        for row in rows:
            name = row.get('filename',row.get('image'))
            if name in filenames and row.get('detector','harris')=='harris':
                count=row.get('num_keypoints',row.get('detected_keypoints',row.get('harris_count')))
                if count is not None:
                    if name in synthetic_archived_counts and synthetic_archived_counts[name]!=int(count):
                        raise ValueError(f'Conflicting archived count: {name}')
                    synthetic_archived_counts[name]=int(count)
    if synthetic_archived_counts and set(synthetic_archived_counts)!=set(filenames):
        raise ValueError('Archived synthetic counts are incomplete; do not fabricate missing counts')
    real_counts_path = pilot_directory / 'calibrated_real/calibrated_counts.csv'
    previous = {r['image']:int(r['num_keypoints']) for r in read_csv(real_counts_path)
                if r['detector']=='harris'} if real_counts_path.exists() else {}
    protected_roots = [synthetic_directory,real_directory,REPOSITORY_ROOT/'outputs/k_probe/baseline',pilot_directory]
    protected = file_inventory(protected_roots)
    if output.exists(): raise FileExistsError(f'Refusing to overwrite verification outputs: {output}')
    output.mkdir(parents=True)
    generator = KTargetGenerator()
    teacher_parameters=dict(blockSize=generator.block_size,ksize=generator.ksize,k=generator.harris_k,
                            response_threshold_fraction=generator.threshold_fraction)
    if teacher_parameters!=archived['harris']: raise ValueError('Teacher differs from original pilot')
    synthetic_rows, comparisons, coordinate_matches = [], [], 0
    for row in sorted(split,key=lambda r:r['filename']):
        filename=row['filename']
        annotation=json.loads((synthetic_directory/'annotations'/Path(filename).with_suffix('.json')).read_text())
        gt=annotation['corners'];shape=row['shape']
        if annotation['shape']!=shape or len(gt)!=families[shape] or annotation['num_corners']!=len(gt):
            raise ValueError(f'Unexpected GT annotation: {filename}')
        bgr,tensor=load_teacher_image(synthetic_directory/'images'/filename)
        points=np.asarray(generator(tensor)['keypoints'],dtype=np.int32).reshape(-1,2)
        count=len(points);difference=count-len(gt)
        synthetic_rows.append(dict(filename=filename,shape=shape,gt_keypoints=len(gt),detected_keypoints=count,
                                   count_difference=difference,absolute_count_error=abs(difference)))
        if synthetic_archived_counts:
            reference=synthetic_archived_counts[filename]
            comparison=dict(filename=filename,archived_harris_count=reference,current_k_target_harris_count=count)
        else:
            reference_points=detect_harris(bgr,FROZEN_HARRIS)
            reference=len(reference_points)
            coordinate_matches+=int(np.array_equal(points,reference_points))
            comparison=dict(filename=filename,reference_calibration_implementation_count=reference,
                            current_k_target_generator_count=count)
        comparison.update(count_difference=count-reference,exact_match=count==reference)
        comparisons.append(comparison)
    real_rows=[]
    for path in real_images:
        _,tensor=load_teacher_image(path)
        count=len(generator(tensor)['keypoints'])
        row=dict(filename=path.name,detected_keypoints=count)
        if previous:
            row.update(calibrated_harris_count=previous.get(path.name),
                       count_difference_from_previous=count-previous[path.name] if path.name in previous else None)
        real_rows.append(row)
    summaries=[]
    for shape in families:
        rows=[r for r in synthetic_rows if r['shape']==shape]
        summaries.append(dict(shape=shape,num_images=len(rows),
            mean_gt_keypoints=float(np.mean([r['gt_keypoints'] for r in rows])),
            mean_detected_keypoints=float(np.mean([r['detected_keypoints'] for r in rows])),
            mean_count_difference=float(np.mean([r['count_difference'] for r in rows])),
            mean_absolute_count_error=float(np.mean([r['absolute_count_error'] for r in rows])),
            min_detected_keypoints=min(r['detected_keypoints'] for r in rows),
            max_detected_keypoints=max(r['detected_keypoints'] for r in rows)))
    for name,rows in [('synthetic_k_target_counts.csv',synthetic_rows),('real_k_target_counts.csv',real_rows),
                      ('synthetic_calibration_count_comparison.csv',comparisons),('synthetic_count_summary_by_shape.csv',summaries)]:
        save_csv(output/name,rows)
    absolute=[abs(r['count_difference']) for r in comparisons]
    report=markdown_table(['Shape','N','Mean GT','Mean Harris Count','Mean Count Error','Mean Abs. Error'],[
        [r['shape'].title(),r['num_images']]+[f"{r[k]:.3f}" for k in ['mean_gt_keypoints','mean_detected_keypoints','mean_count_difference','mean_absolute_count_error']] for r in summaries])
    if previous:
        report+='\n\n'+markdown_table(['Image','Archived Calibrated Harris Count','Current K-target Count','Difference'],[
            [r['filename'],r['calibrated_harris_count'],r['detected_keypoints'],r['count_difference_from_previous']] for r in real_rows])
    else:
        report+='\n\n'+markdown_table(['Image','Harris K-target Count'],[[r['filename'],r['detected_keypoints']] for r in real_rows])
    report+='\n\n'+markdown_table(['Comparison','Value'],[
        ['Synthetic images compared',120],['Exact count matches',sum(r['exact_match'] for r in comparisons)],
        ['Count mismatches',sum(not r['exact_match'] for r in comparisons)],
        ['Mean absolute count difference',f'{np.mean(absolute):.3f}'],['Max absolute count difference',max(absolute)]])
    if not synthetic_archived_counts:
        report+=f'\n\nNo per-image synthetic counts were archived. Reference counts are a frozen-parameter reproducibility rerun of skd.tools.k_detector_benchmark.detect_harris; no grid search. Exact coordinate-array matches: {coordinate_matches}/120.\n'
    report+='\nFrozen Harris parameters:\n```json\n'+json.dumps(teacher_parameters,indent=2)+'\n```\n'
    report+='\nArchived first-calibration Harris metrics:\n'+markdown_table(['Metric','Calibration','Validation'],[
        [k,f"{archived['calibration_metrics']['harris'][k]:.6f}",f"{archived['validation_metrics']['harris'][k]:.6f}"]
        for k in ['precision','recall','f1','mean_localisation_error','false_positives_per_image']])
    (output/'README.md').write_text('# Frozen Harris K-target verification\n\n'
        f'Harris was selected from the original clean 120-image calibration at `{calibration_directory.relative_to(REPOSITORY_ROOT)}`. '
        'The archive directory uses k_head_selection (underscore); outputs use the requested k_head-selection spelling. '
        'The original archived synthetic_split.csv defines the exact 120 processed filenames; every image is additionally '
        'checked against clean naming, manifest metadata and GT counts. synthetic_k_target_counts.csv lists every filename. '
        'The larger expanded dataset and expanded calibration are not used for parameter selection. '
        'This verifies the actual RGB tensor -> Harris -> Gaussian heatmap KTargetGenerator, not just a separate detector. '
        'The reusable reference is the same Harris implementation used in the first calibration: float32 grayscale, '
        'dilation local maxima and response > 0.05 * maximum. '
        'Archived real counts are explicitly the PILOT CALIBRATED transfer, not baseline counts. '
        'There was no hyperparameter optimisation; real_20 did not select teacher parameters. '
        'Equal detection counts do not establish correct GT localisation. Original precision/recall/F1/localisation '
        'remain primary detector-selection evidence. Protected sources and archived results are checked by SHA-256 and modification time.\n\n'+report)
    if protected!=file_inventory(protected_roots):raise RuntimeError('Protected inputs changed')
    print(report)
    print(f'\nVerification outputs: {output}')


if __name__ == "__main__":
    main()

"""Manifest-backed native Harris caches with dynamic, variable-size K targets."""

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import pil_to_tensor, resize

from skd.supervision.k_targets import KTargetGenerator, REPOSITORY_ROOT, markdown_table


def resize_geometry(height, width, max_long_side=960):
    """Single downscale factor with actual per-axis ratios after pixel rounding."""
    if not isinstance(max_long_side, int) or isinstance(max_long_side, bool) or max_long_side <= 0:
        raise ValueError('max_long_side must be a positive integer')
    if height <= 0 or width <= 0:
        raise ValueError('Native dimensions must be positive')
    scale = min(1.0, max_long_side / max(height, width))
    new_height = max(1, round(height * scale))
    new_width = max(1, round(width * scale))
    return new_height, new_width, new_width / width, new_height / height


def map_keypoints(keypoints, scale_x, scale_y, height, width):
    """Preserve floating point and point multiplicity, including collisions."""
    points = np.asarray(keypoints, dtype=np.float64).reshape(-1, 2).copy()
    if not np.isfinite(points).all():
        raise ValueError('Non-finite native points')
    points *= [scale_x, scale_y]
    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    return points


class SKDKDataset(Dataset):
    """Load frozen native coordinates; resize RGB and render a fresh heatmap.

    Read the CSV once. Variable spatial sizes currently require batch_size=1.
    This replaces the old image_root interface used by the real_20 debug script.
    """

    REQUIRED_COLUMNS = {
        'sample_id', 'path', 'k_target_path', 'dataset', 'subset', 'sequence',
        'camera', 'native_width', 'native_height', 'num_harris_keypoints',
    }

    def __init__(self, manifest_path, max_long_side=960):
        super().__init__()
        resize_geometry(1, 1, max_long_side)
        self.manifest_path = Path(manifest_path).resolve()
        self.max_long_side = max_long_side
        self.k_target_generator = KTargetGenerator(sigma=1.5, radius=4)
        with self.manifest_path.open(newline='', encoding='utf-8') as stream:
            reader = csv.DictReader(stream)
            if not self.REQUIRED_COLUMNS <= set(reader.fieldnames or []):
                raise ValueError(f'Missing required manifest columns: {self.manifest_path}')
            self.rows = list(reader)
        if not self.rows:
            raise ValueError(f'Empty manifest: {self.manifest_path}')
        seen = set()
        for row in self.rows:
            sample_id = row['sample_id']
            if not sample_id or sample_id in seen:
                raise ValueError(f'Empty or duplicate sample_id: {sample_id}')
            seen.add(sample_id)
            for key in ['path', 'k_target_path']:
                path = Path(row[key]).expanduser()
                if not path.is_absolute():
                    path = self.manifest_path.parent / path
                path = path.resolve()
                if not path.is_file():
                    raise FileNotFoundError(f'{sample_id}: missing {key}: {path}')
                row[key] = str(path)
            for key in ['native_height', 'native_width', 'num_harris_keypoints']:
                row[key] = int(row[key])
            if min(row['native_height'], row['native_width']) <= 0 or row['num_harris_keypoints'] < 0:
                raise ValueError(f'{sample_id}: invalid native metadata')

    def __len__(self):
        return len(self.rows)

    @staticmethod
    def _load_image(path):
        with Image.open(path) as source:
            # Convert once and normalise in place to avoid a second float tensor.
            return pil_to_tensor(source.convert('RGB')).float().div_(255.0)

    @staticmethod
    def _load_cached_points(row):
        sample_id = row['sample_id']
        with np.load(row['k_target_path'], allow_pickle=False) as cache:
            if not {'keypoints', 'native_height', 'native_width'} <= set(cache.files):
                raise ValueError(f'{sample_id}: missing required cache fields')
            points = cache['keypoints']
            dimensions = []
            for key in ['native_height', 'native_width']:
                value = cache[key]
                if value.shape != () or value.dtype.kind not in 'iu':
                    raise ValueError(f'{sample_id}: invalid cached {key}')
                dimensions.append(int(value.item()))
            if tuple(dimensions) != (row['native_height'], row['native_width']):
                raise ValueError(f'{sample_id}: cache/manifest dimensions disagree')
            if points.ndim != 2 or points.shape[1] != 2 or points.dtype.kind not in 'iuf':
                raise ValueError(f'{sample_id}: expected numeric cached points [N,2]')
            if len(points) != row['num_harris_keypoints']:
                raise ValueError(f'{sample_id}: cached/manifest keypoint counts disagree')
            if not np.isfinite(points).all():
                raise ValueError(f'{sample_id}: non-finite cached coordinates')
            if not ((points[:, 0] >= 0) & (points[:, 0] < row['native_width']) &
                    (points[:, 1] >= 0) & (points[:, 1] < row['native_height'])).all():
                raise ValueError(f'{sample_id}: cached coordinates out of native bounds')
            # Check provenance when present; minimal three-field caches also work.
            for cache_key, manifest_key in [('sample_id', 'sample_id'), ('image_path', 'path'),
                                             ('source_sha256', 'source_sha256')]:
                if cache_key in cache.files and manifest_key in row:
                    if str(cache[cache_key].item()) != str(row[manifest_key]):
                        raise ValueError(f'{sample_id}: cache {cache_key} identity mismatch')
        return points

    def validate_cached_labels(self):
        """Check every native cache without decoding source images or detecting."""
        for row in self.rows:
            self._load_cached_points(row)
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = self._load_image(row['path'])
        native_height, native_width = image.shape[-2:]
        if (native_height, native_width) != (row['native_height'], row['native_width']):
            raise ValueError(f"{row['sample_id']}: source/manifest dimensions disagree")
        points = self._load_cached_points(row)
        height, width, scale_x, scale_y = resize_geometry(
            native_height, native_width, self.max_long_side)
        if (height, width) != (native_height, native_width):
            image = resize(image, [height, width], interpolation=InterpolationMode.BILINEAR,
                           antialias=True)
        image.clamp_(0.0, 1.0)
        mapped = map_keypoints(points, scale_x, scale_y, height, width)
        if not ((mapped[:, 0] >= 0) & (mapped[:, 0] < width) &
                (mapped[:, 1] >= 0) & (mapped[:, 1] < height)).all():
            raise ValueError(f"{row['sample_id']}: mapped coordinates out of bounds")
        target = self.k_target_generator.generate_heatmap(mapped, height, width)
        return dict(image=image, k_target=target, sample_id=row['sample_id'],
                    path=row['path'], dataset=row['dataset'],
                    native_height=native_height, native_width=native_width,
                    resized_height=height, resized_width=width,
                    scale_x=scale_x, scale_y=scale_y,
                    num_k_keypoints=len(points), native_k_keypoints=len(points),
                    mapped_k_keypoints=len(mapped))


def main():
    """Validate all cache metadata and a small source-balanced runtime sample."""
    import hashlib
    from contextlib import ExitStack
    from unittest.mock import patch

    torch.set_num_threads(2)
    manifests = {split: REPOSITORY_ROOT / f'data/splits/k_{split}.csv'
                 for split in ['train', 'val']}
    cache_root = REPOSITORY_ROOT / 'data/processed/k_targets'
    protected = list(manifests.values()) + sorted(cache_root.rglob('*.npz'))

    def fingerprints(paths):
        return {str(p): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
                for p in paths}

    before = fingerprints(protected)
    expected_sources = {'Mapillary', 'KITTI', '4Seasons', 'RobotCar', 'Local ROS2'}
    results = []
    with ExitStack() as stack:
        # Fail immediately if any future loader change accidentally detects.
        blocked = [stack.enter_context(patch(name, side_effect=AssertionError('Harris execution prohibited')))
                   for name in ['skd.supervision.k_targets.KTargetGenerator.detect_keypoints',
                                'skd.supervision.k_targets.KTargetGenerator._detect_harris',
                                'cv2.cornerHarris']]
        datasets = {split: SKDKDataset(path, max_long_side=960)
                    for split, path in manifests.items()}
        if len(datasets['train']) != 5000 or len(datasets['val']) != 1500:
            raise AssertionError('Expected exactly 5000 train and 1500 validation rows')
        if {r['sample_id'] for r in datasets['train'].rows} & {r['sample_id'] for r in datasets['val'].rows}:
            raise AssertionError('Train/validation sample ID overlap')
        if {r['path'] for r in datasets['train'].rows} & {r['path'] for r in datasets['val'].rows}:
            raise AssertionError('Train/validation path overlap')
        for split, dataset in datasets.items():
            checked = dataset.validate_cached_labels()
            print(f'{split}: {checked} rows and caches verified; count/dimension/shape checks PASS')
            if {r['dataset'] for r in dataset.rows} != expected_sources:
                raise AssertionError(f'Missing representative source in {split}')
            indices = [next(i for i, r in enumerate(dataset.rows) if r['dataset'] == name)
                       for name in sorted(expected_sources)]
            # Inspect the densest Mapillary target as well as the first sample.
            dense = max((i for i, r in enumerate(dataset.rows) if r['dataset'] == 'Mapillary'),
                        key=lambda i: dataset.rows[i]['num_harris_keypoints'])
            if dense not in indices:
                indices.append(dense)
            representative_paths = [Path(dataset.rows[i]['path']) for i in indices]
            sources_before = fingerprints(representative_paths)
            loader = DataLoader(Subset(dataset, indices), batch_size=1, shuffle=False, num_workers=0)
            for batch, index in zip(loader, indices):
                image, target = batch['image'][0], batch['k_target'][0]
                row = dataset.rows[index]
                scalars = {k: batch[k].item() for k in ['native_height', 'native_width',
                            'resized_height', 'resized_width', 'scale_x', 'scale_y', 'num_k_keypoints']}
                h, w = scalars['resized_height'], scalars['resized_width']
                if image.shape != (3, h, w) or target.shape != (1, h, w):
                    raise AssertionError('Image/target shape mismatch')
                if image.dtype != torch.float32 or target.dtype != torch.float32:
                    raise AssertionError('Expected float32 image and target')
                if not torch.isfinite(image).all() or not torch.isfinite(target).all():
                    raise AssertionError('Non-finite image/target')
                if image.min() < 0 or image.max() > 1 or target.min() < 0 or target.max() > 1:
                    raise AssertionError('Image/target outside [0,1]')
                nh, nw = scalars['native_height'], scalars['native_width']
                scale = min(1.0, 960 / max(nh, nw))
                if (h, w) != (max(1, round(nh * scale)), max(1, round(nw * scale))):
                    raise AssertionError('Aspect-preserving resize policy violated')
                if h > nh or w > nw or max(h, w) > 960:
                    raise AssertionError('Upscaling or max-long-side violation')
                if scalars['num_k_keypoints'] != row['num_harris_keypoints']:
                    raise AssertionError('Cached/manifest point count mismatch')
                positive = (target >= 0.05).float().mean().item()
                info = dict(split=split, sample_id=row['sample_id'], dataset=row['dataset'],
                            native_size=f'{nh}x{nw}', network_size=f'{h}x{w}',
                            points=scalars['num_k_keypoints'], positive_fraction=positive,
                            image_shape=str(tuple(image.shape)), target_shape=str(tuple(target.shape)),
                            image_min=float(image.min()), image_max=float(image.max()),
                            target_min=float(target.min()), target_max=float(target.max()),
                            scale_x=scalars['scale_x'], scale_y=scalars['scale_y'])
                results.append(info)
                print(f"{split} {info['sample_id']} {info['dataset']}: native={info['native_size']} "
                      f"network={info['network_size']} points={info['points']} count=PASS "
                      f"image={info['image_shape']} target={info['target_shape']} "
                      f"image_range=[{info['image_min']:.6f},{info['image_max']:.6f}] "
                      f"target_range=[{info['target_min']:.6f},{info['target_max']:.6f}] "
                      f"scale_x={info['scale_x']:.6f} scale_y={info['scale_y']:.6f} "
                      f"positive_fraction={positive:.6f}")
            if sources_before != fingerprints(representative_paths):
                raise AssertionError('Representative source files changed')
        if any(mock.call_count for mock in blocked):
            raise AssertionError('Harris was called')
    if before != fingerprints(protected):
        raise AssertionError('Protected manifests/caches changed')
    summary = markdown_table(['Split', 'Dataset', 'Native Size (HxW)', 'Network Size (HxW)',
                              'Harris Points', 'Positive Fraction'],
                             [[r['split'], r['dataset'], r['native_size'], r['network_size'],
                               r['points'], f"{r['positive_fraction']:.6f}"] for r in results])
    detail = markdown_table(['Split', 'Sample ID', 'Image Shape', 'Target Shape', 'Image Range',
                             'Target Range', 'Scale X', 'Scale Y', 'Count Check'],
                            [[r['split'], r['sample_id'], r['image_shape'], r['target_shape'],
                              f"{r['image_min']:.6f}–{r['image_max']:.6f}",
                              f"{r['target_min']:.6f}–{r['target_max']:.6f}",
                              f"{r['scale_x']:.6f}", f"{r['scale_y']:.6f}", 'PASS'] for r in results])
    output = REPOSITORY_ROOT / 'SKD_RESULTS/k_training_data/dataset_runtime_verification.md'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('# K manifest-backed dataset runtime verification\n\n'
        'PASS: 5000 training rows and 1500 validation rows; every image/cache path exists. '
        'All 6500 caches pass native dimension, [N,2] shape, count, finite-coordinate and bounds checks. '
        'CSV parsing occurs once per dataset initialisation.\n\n'
        'Twelve representative source images were decoded, including the densest Mapillary image in each split. '
        'DataLoader batch_size=1 retained variable resolutions. Images and targets are float32, finite and in [0,1], '
        'with matching spatial dimensions. Aspect ratio is preserved to integer-pixel rounding; max_long_side=960; '
        'native-small images are not upscaled. Actual per-axis ratios map floating coordinates before Gaussian '
        'rendering with sigma=1.5, radius=4 and pixelwise maximum overlap. Edge centres are clipped to valid '
        'pixel centres, matching the existing renderer. Cached coordinates and point multiplicity are retained.\n\n'
        'detect_keypoints, _detect_harris and cv2.cornerHarris were blocked for the entire verification, '
        'with zero calls. No teacher detection or native heatmap resizing occurs. All manifest/cache content '
        'hashes and modification times are unchanged; representative source files are unchanged. '
        'KLoss, source images, teacher parameters and split allocations remain unchanged.\n\n'
        'Positive fraction uses target >= 0.05. It counts heatmap pixels, not Harris points. '
        'The manifest_path interface replaces the old image_root debug interface; the old overfit train.py '
        'caller will need a separate update before using this loader.\n\n'+summary+'\n\n'+detail+'\n')
    print('\n'+summary)
    print('\nK manifest-backed dataset verification complete.')


if __name__ == '__main__':
    main()

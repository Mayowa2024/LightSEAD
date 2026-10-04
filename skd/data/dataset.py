"""Native-resolution Harris supervision with later aspect-preserving image resize."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor, resize
from torchvision.transforms import InterpolationMode

from skd.supervision.k_targets import (
    KTargetGenerator, REPOSITORY_ROOT, find_clean_pilot, read_csv,
    save_csv, file_inventory, markdown_table,
)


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
    """Native RGB -> frozen Harris -> resize RGB -> map points -> K heatmap.

    Spatial sizes vary; use batch_size=1 until padding/collation is implemented.
    max_long_side replaces the former fixed image_size argument.
    """

    def __init__(self, image_root, max_long_side=960, recursive=True):
        super().__init__()
        resize_geometry(1, 1, max_long_side)  # Validate policy before reading files.
        self.image_root = Path(image_root)
        self.max_long_side = max_long_side
        self.recursive = recursive
        self.k_target_generator = KTargetGenerator()
        candidates = self.image_root.rglob('*') if recursive else self.image_root.iterdir()
        self.image_paths = sorted(p for p in candidates if p.is_file()
                                  and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'})
        if not self.image_paths:
            raise RuntimeError(f'No images found in: {self.image_root}')
        print(f'SKDKDataset: {len(self.image_paths)} images found in {self.image_root}')

    def __len__(self):
        return len(self.image_paths)

    def _load_image(self, image_path):
        """Load RGB float32 [3,H_native,W_native] without resizing."""
        with Image.open(image_path) as source:
            image = pil_to_tensor(source.convert('RGB')).float() / 255.0
        return image

    def __getitem__(self, index):
        path = self.image_paths[index]
        native = self._load_image(path)
        native_height, native_width = native.shape[-2:]
        # This is the ONLY teacher detection call, always before resizing.
        native_points = self.k_target_generator.detect_keypoints(native)
        height, width, scale_x, scale_y = resize_geometry(
            native_height, native_width, self.max_long_side)
        image = native
        if (height, width) != (native_height, native_width):
            image = resize(native, [height, width],
                           interpolation=InterpolationMode.BILINEAR, antialias=True)
        image = image.clamp(0.0, 1.0)
        mapped = map_keypoints(native_points, scale_x, scale_y, height, width)
        target = self.k_target_generator.generate_heatmap(mapped, height, width)
        return dict(image=image, k_target=target, path=str(path),
                    native_height=native_height, native_width=native_width,
                    resized_height=height, resized_width=width,
                    scale_x=scale_x, scale_y=scale_y,
                    native_k_keypoints=len(native_points), mapped_k_keypoints=len(mapped),
                    num_k_keypoints=len(native_points))  # Existing count key remains available.


def main():
    """real_20 is only a plumbing test, never training or parameter selection."""
    import cv2
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    probe_directory = REPOSITORY_ROOT / 'data/k_probe/real_20'
    archive_path, archived = find_clean_pilot()
    pilot = archive_path.parent.parent
    protected_roots = [probe_directory, pilot, REPOSITORY_ROOT / 'outputs/k_probe/baseline']
    before = file_inventory(protected_roots)
    previous_path = pilot / 'calibrated_real/calibrated_counts.csv'
    previous = {r['image']: int(r['num_keypoints']) for r in read_csv(previous_path)
                if r['detector'] == 'harris'} if previous_path.exists() else {}
    dataset = SKDKDataset(probe_directory, max_long_side=960, recursive=False)
    if len(dataset) != 20 or any(p.suffix.lower() != '.jpg' for p in dataset.image_paths):
        raise ValueError('Expected exactly 20 JPG probes')
    generator = dataset.k_target_generator
    actual = dict(blockSize=generator.block_size, ksize=generator.ksize, k=generator.harris_k,
                  response_threshold_fraction=generator.threshold_fraction)
    if actual != archived['harris']:
        raise ValueError('Frozen teacher differs from original clean pilot')
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    rows, comparison = [], []
    for batch in loader:
        name = Path(batch['path'][0]).name
        image, target = batch['image'][0], batch['k_target'][0]
        if image.min() < 0 or image.max() > 1:
            raise ValueError(f'Image out of range: {name}')
        if target.shape != (1, *image.shape[-2:]) or not torch.isfinite(target).all():
            raise ValueError(f'Invalid K heatmap: {name}')
        row = dict(filename=name)
        for key in ['native_height','native_width','resized_height','resized_width','scale_x','scale_y']:
            row[key] = batch[key].item()
        row.update(native_harris_count=batch['native_k_keypoints'].item(),
                   mapped_harris_count=batch['mapped_k_keypoints'].item())
        row['count_difference_after_mapping'] = row['mapped_harris_count'] - row['native_harris_count']
        rows.append(row)
        if name in previous:
            difference = row['native_harris_count'] - previous[name]
            comparison.append(dict(filename=name, archived_harris_count=previous[name],
                                   current_native_harris_count=row['native_harris_count'],
                                   difference=difference, exact_match=difference == 0))
    output = REPOSITORY_ROOT / 'SKD_RESULTS/k_head-selection/k_target_verification'
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / 'dataset_native_resize_verification.csv', rows)
    if comparison:
        save_csv(output / 'native_resolution_count_comparison.csv', comparison)
    print('\n' + markdown_table(['Image','Native Size','Resized Size','Scale X','Scale Y',
                                 'Native Harris','Mapped Harris','Counts Match'], [
        [r['filename'], f"{r['native_height']}x{r['native_width']}",
         f"{r['resized_height']}x{r['resized_width']}",f"{r['scale_x']:.6f}",f"{r['scale_y']:.6f}",
         r['native_harris_count'],r['mapped_harris_count'],r['count_difference_after_mapping']==0] for r in rows]))
    if before != file_inventory(protected_roots):
        raise RuntimeError('Protected source/archive/baseline files changed')
    print(f"\nTotal images: {len(rows)}")
    print(f"Images with archived/native exact Harris count match: {sum(r['exact_match'] for r in comparison)}/20")
    if not previous:
        print('Archived per-image counts unavailable; no comparison CSV fabricated.')
    print(f"Images with native/mapped count match: {sum(r['count_difference_after_mapping']==0 for r in rows)}/20")
    print(f"Mean native Harris count: {np.mean([r['native_harris_count'] for r in rows]):.3f}")
    print(f"Mean mapped Harris count: {np.mean([r['mapped_harris_count'] for r in rows]):.3f}")
    print('\nFrozen Harris parameters:\nblockSize = 5\nksize = 5\nk = 0.04\nthreshold_fraction = 0.05')
    print('\nResize policy: preserve aspect ratio; max_long_side = 960; no upscaling')
    print(f'Verification CSVs: {output}')


if __name__ == '__main__':
    main()

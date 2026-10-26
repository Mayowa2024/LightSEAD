import torch
import torch.nn.functional as F


def sample_features_at_points(feature_map, points_xy):
    """
    Bilinearly sample a C-dimensional feature vector
    at every (x, y) point.

    Args:
        feature_map: [1, C, H, W]
        points_xy:   [N, 2]

    Returns:
        sampled_features: [N, C]
    """

    _, channels, height, width = feature_map.shape

    x = points_xy[:, 0]
    y = points_xy[:, 1]

    x_norm = 2.0 * x / (width - 1) - 1.0
    y_norm = 2.0 * y / (height - 1) - 1.0

    grid = torch.stack(
        [x_norm, y_norm],
        dim=1
    )

    grid = grid.view(1, -1, 1, 2)

    sampled = F.grid_sample(
        feature_map,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True
    )

    # [1, C, N, 1] -> [N, C]
    sampled = sampled[0, :, :, 0].transpose(0, 1)

    return sampled
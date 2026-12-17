
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F


def _extract_segment_features(x1: torch.Tensor, # [B, N]
                              y1: torch.Tensor, # [B, N]
                              x2: torch.Tensor, # [B, N]
                              y2: torch.Tensor, # [B, N]
                              image: torch.Tensor, # [B, H, W]
                              num_points: int,
                              strategy: Callable[..., torch.Tensor],
                              strategy_kwargs: dict | None = None):
    """
    Complete sampling pipeline for one line segment:
        1. Generate relative positions.
        2. Interpolate coordinates.
        3. Generate three-pixel neighbourhood.
        4. Extract mask values.

    Returns:
        Tensor of shape [B, N, 3*num_points].
    """
    if strategy_kwargs is None:
        strategy_kwargs = {}

    positions = strategy(num_points=num_points, device=image.device, dtype=torch.float32, image=image, x1=x1, y1=y1, x2=x2, y2=y2, **strategy_kwargs,)

    H, W = image.shape[-2:]
    B = image.shape[0]

    x_interp = (x1.unsqueeze(-1) + (x2 - x1).unsqueeze(-1) * positions)
    y_interp = (y1.unsqueeze(-1) + (y2 - y1).unsqueeze(-1) * positions)

    # Preserve the original implementation's truncation behaviour.
    x_interp = torch.clamp(x_interp.long(), min=0, max=W-1)
    y_interp = torch.clamp(y_interp.long(), min=0, max=H-1)

    x_plus_1 = torch.clamp(x_interp + 1, max=W-1)
    y_plus_1 = torch.clamp(y_interp + 1, max=H-1)

    x_final = torch.cat([x_interp, x_interp, x_plus_1], dim=-1,)
    y_final = torch.cat([y_interp, y_plus_1, y_interp], dim=-1,)

    batch_indices = torch.arange(B, device=image.device).view(B, 1, 1)
    features = image[batch_indices, y_final, x_final]

    return features


# Extended-line geometry
def _extended_line(points1: torch.Tensor, # [B, N, 2]
                   points2: torch.Tensor, # [B, N, 2]
                   image: torch.Tensor,   # [B, H, W]
                   sample_n_inside: int = 20,
                   sample_n_outside: int = 15,
                   extend_length: int = 8,
                   strategy_name: str = "uniform",
                   strategy_kwargs: dict | None = None):
    """
    Shared extended-line pipeline.
    The selected strategy is applied separately to:

        1. Extended source -> source.
        2. Source -> target.
        3. Target -> extended target.

    The three resulting feature tensors are concatenated in that order.
    """
    if strategy_kwargs is None:
        strategy_kwargs = {}

    B, N, _ = points1.shape  # B: batch size, N: number of point pairs
    H, W = image.shape[-2:]
    height, width = H,W

    batch_A = points1
    batch_B = points2
    # direction vector
    directions = batch_B - batch_A  # (N, 2)

    lengths = torch.norm(directions, dim=2, keepdim=True)  # (N, 1)
    lengths = lengths.masked_fill(lengths == 0, 1e-8)
    directions_norm = directions / lengths  # (N, 2)

    extended_A = batch_A - directions_norm * extend_length  # (N, 2)
    extended_B = batch_B + directions_norm * extend_length  # (N, 2)

    # NOTE: In the original source code, this was rounded, but we concluded that
    #       this was a mistake, so we changed it to floor instead. Please check
    #       report if needed.
    extended_A = torch.floor(extended_A).long()
    extended_B = torch.floor(extended_B).long()

    extended_A[..., 0] = extended_A[..., 0].clamp(0, width - 1)
    extended_A[..., 1] = extended_A[..., 1].clamp(0, height - 1)
    extended_B[..., 0] = extended_B[..., 0].clamp(0, width - 1)
    extended_B[..., 1] = extended_B[..., 1].clamp(0, height - 1)

    extend_x1,extend_y1 = extended_A[...,0],extended_A[...,1]
    extend_x2,extend_y2 = extended_B[...,0],extended_B[...,1]

    x1, y1 = points1[..., 0], points1[..., 1]
    x2, y2 = points2[..., 0], points2[..., 1]

    strategy_fn = lambda **kwargs: _generate_positions(strategy_name, **kwargs, **strategy_kwargs)

    # Sample the three segments.
    # Segment 1: extended source -> source.
    features1 = _extract_segment_features(extend_x1, extend_y1, x1, y1, image, num_points=sample_n_outside,
        strategy=strategy_fn)

    # Segment 2: source -> target.
    features_inside = _extract_segment_features(x1, y1, x2, y2, image, num_points=sample_n_inside,
        strategy=strategy_fn)

    # Segment 3: target -> extended target.
    features2 = _extract_segment_features(x2, y2, extend_x2, extend_y2, image, num_points=sample_n_outside,
        strategy=strategy_fn)

    # Preserve original feature order.
    features = torch.cat([features1, features_inside, features2], dim=2)

    return features


# Sampling-position helpers

def _uniform_positions(num_points, device, dtype):
    """
    Uniformly spaced positions in [0, 1].

    Returns:
        Tensor with shape [1, 1, num_points].
    """
    positions = torch.linspace(0.0, 1.0, steps=num_points, device=device, dtype=dtype)
    return positions.view(1, 1, num_points)

def _truncated_normal_positions(num_points, device, dtype, mean=0.5, std=0.2):
    """
    Deterministic samples from a normal distribution truncated to [0, 1].
    Uses evenly spaced quantiles of the truncated distribution, rather than random samples.
    """
    if num_points <= 0:
        raise ValueError("num_points must be greater than zero")

    if std <= 0:
        raise ValueError("std must be greater than zero")

    # Standardised lower and upper truncation boundaries.
    lower = (0.0 - mean) / std
    upper = (1.0 - mean) / std

    sqrt_two = torch.sqrt(torch.tensor(2.0, device=device, dtype=dtype))

    def normal_cdf(value):
        return 0.5 * (1.0 + torch.erf(value / sqrt_two))

    lower_cdf = normal_cdf(torch.tensor(lower, device=device, dtype=dtype))
    upper_cdf = normal_cdf(torch.tensor(upper, device=device, dtype=dtype))

    # Midpoint quantiles avoid placing samples exactly at the boundaries.
    quantiles = (torch.arange(num_points, device=device, dtype=dtype) + 0.5) / num_points
    probabilities = lower_cdf + quantiles * (upper_cdf - lower_cdf)

    # Inverse standard normal CDF.
    z = sqrt_two * torch.erfinv(2.0 * probabilities - 1.0)

    positions = mean + std * z
    positions = positions.clamp(0.0, 1.0)

    return positions.sort().values.view(1, 1, num_points)

def _normal_positions(num_points, device, dtype, std=0.2):
    """
    Normal distribution centred at 0.5.
    More samples are concentrated around the middle of the segment.
    """
    return _truncated_normal_positions(num_points=num_points, device=device, dtype=dtype, mean=0.5, std=std)

def _bimodal_positions(num_points, device, dtype, peak=0.2, std=0.12):
    """
    Two truncated normal distributions.

    One distribution is centred near the beginning of the segment, the other is centred near the end.
    """
    if not 0.0 < peak < 0.5:
        raise ValueError("peak must be between 0 and 0.5")

    n_left = (num_points + 1) // 2
    n_right = num_points // 2

    left = _truncated_normal_positions(num_points=n_left, device=device, dtype=dtype, mean=peak, std=std)
    right = _truncated_normal_positions(num_points=n_right, device=device, dtype=dtype, mean=1.0 - peak, std=std)

    positions = torch.cat([left, right], dim=-1)
    # Keep positions in their order along the line.
    positions = positions.sort(dim=-1).values

    return positions

# Mask-adaptive sampling
def _edge_adaptive_positions(num_points: int,
                             device: torch.device,
                             dtype: torch.dtype,
                             image: torch.Tensor, # [B, H, W]
                             x1: torch.Tensor, # [B, N]
                             y1: torch.Tensor, # [B, N]
                             x2: torch.Tensor, # [B, N]
                             y2: torch.Tensor): # [B, N]
    """
    Sample point pairs on either side of stark difference in the road mask.

    TODO
    ----
    Lower bound on difference, if not enough pairs, sample uniformly.

    """
    if num_points <= 0:
        raise ValueError("num_points must be greater than zero")

    if num_points % 2 == 1:
        raise ValueError("num_points must be an even number when using edge adaptive sampling")

    B, H, W = image.shape
    N = x1.shape[1]
    num_sample_pairs = num_points // 2

    probe_count = 2 * max(H, W) + 1 # For Global-Scale H==W, but it will work in general

    # Relative probe positions
    t = torch.linspace(0.0, 1.0, probe_count, device=device, dtype=dtype).view(1, 1, probe_count)
    t = t.expand(B, N, -1)

    dx = x2 - x1
    dy = y2 - y1

    # Map probe locations between source and target nodes to [0, 1]
    x = x1.unsqueeze(-1) + dx.unsqueeze(-1) * t
    y = y1.unsqueeze(-1) + dy.unsqueeze(-1) * t

    # Convert to range [-1, 1] as expected by torch.grid_sample
    grid_x = (2.0 * x / (W - 1)) - 1.0
    grid_y = (2.0 * y / (H - 1)) - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1)

    # Sample the road mask given the probe coordinates
    grid = grid.reshape(B, 1, N * probe_count, 2)
    probs = F.grid_sample(image.float().unsqueeze(1), grid.float(), padding_mode="border", align_corners=True)
    probs = probs.reshape(B, N, probe_count)

    # Get diff in prob for each probe point and its neighbor
    diffs = (probs[..., 1:] - probs[..., :-1]).abs()

    # Normalize by line length
    line_length = torch.sqrt(dx.square() + dy.square())
    probe_spacing = (line_length / (probe_count - 1)).unsqueeze(-1)
    diffs /= probe_spacing.clamp_min(1e-6)

    # Get highest diff pairs
    topk = torch.topk(diffs, num_sample_pairs).indices
    topk = topk.sort().values

    # Gather left and right probe locations of highest diff pairs
    t_probe_left = t[..., :-1].gather(-1, topk)
    t_probe_right = t[..., 1:].gather(-1, topk)

    # Calculate middle (assume this is the point of highest diff)
    midpoints = 0.5 * (t_probe_left + t_probe_right)
    offset = (0.5 / line_length.clamp_min(1e-6)).unsqueeze(-1)

    # Actual sample position will be one pixel left and right of midpoint
    pos_left = (midpoints - offset).clamp(0.0, 1.0)
    pos_right = (midpoints + offset).clamp(0.0, 1.0)

    positions = torch.stack((pos_left, pos_right), dim=-1).flatten(-2)

    return positions.sort().values # Ensure sampled points are ordered on the line

# Strategy registry

def _generate_positions(strategy_name, num_points, device, dtype, image, x1, y1, x2, y2, **kwargs):
    """
    Select the requested sampling-position strategy.
    """
    if strategy_name == "uniform":
        return _uniform_positions(num_points, device, dtype)

    elif strategy_name == "normal":
        return _normal_positions(num_points, device, dtype, std=kwargs.get("std", 0.2))

    elif strategy_name == "bimodal":
        return _bimodal_positions(num_points, device, dtype, peak=kwargs.get("peak", 0.2), std=kwargs.get("std", 0.12))

    elif strategy_name == "edge_adaptive":
        return _edge_adaptive_positions(num_points=num_points, device=device, dtype=dtype, image=image, x1=x1, y1=y1, x2=x2, y2=y2,)

    else:
        raise ValueError(f"Unknown extended-line sampling strategy: {strategy_name}")

# Public strategy functions

def uniform(points1, points2, image, sample_n_inside=20, sample_n_outside=15):
    """Uniform sampling baseline."""
    return _extended_line(points1, points2, image, sample_n_inside=sample_n_inside, sample_n_outside=sample_n_outside, strategy_name="uniform")


def normal(points1, points2, image, sample_n_inside=20, sample_n_outside=15):
    """Normal sampling, concentrated around each segment's midpoint."""
    return _extended_line(points1, points2, image, sample_n_inside=sample_n_inside, sample_n_outside=sample_n_outside, strategy_name="normal", strategy_kwargs={"std": 0.2})


def bimodal(points1, points2, image, sample_n_inside=20, sample_n_outside=15):
    """Bimodal sampling, concentrated near both ends of each segment."""
    return _extended_line(points1, points2, image, sample_n_inside=sample_n_inside, sample_n_outside=sample_n_outside, strategy_name="bimodal", strategy_kwargs={"peak": 0.2, "std": 0.12})


def edge_adaptive(points1, points2, image, sample_n_inside=20, sample_n_outside=15):
    """Mask-adaptive sampling, favouring transitions and low mask values."""
    return _extended_line(
        points1, points2, image, sample_n_inside=sample_n_inside, sample_n_outside=sample_n_outside, strategy_name="edge_adaptive", strategy_kwargs={"probe_multiplier": 8, "gradient_weight": 1.0, "low_mask_weight": 0.5, })


# Used by TopoNet to select the requested strategy.
SAMPLING_STRATEGIES = {"uniform": uniform, "normal": normal, "bimodal": bimodal, "edge_adaptive": edge_adaptive}
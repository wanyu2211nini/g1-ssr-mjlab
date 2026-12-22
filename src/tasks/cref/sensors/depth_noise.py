"""G1 optical-depth perturbations. All distances are in metres."""
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F


@dataclass
class DepthNoiseCfg:
    seed: int = 42
    strength: float = 1.0
    curriculum: bool = False
    clean_fraction: float = .25
    light_fraction: float = .25
    k: float = .005
    max_sigma: float = .05
    scale: tuple[float, float] = (.98, 1.02)
    self_sigma: float = .1
    edge_threshold: float = .08
    edge_radius: int = 0
    edge_drop: tuple[float, float] = (0., .20)
    flying: tuple[float, float] = (.05, .15)
    blob_prob: float = 1.
    blob_count: tuple[int, int] = (1, 3)
    blob_size: tuple[int, int] = (1, 2)
    max_holes: float = .05
    invalid_fill: Literal["far", "local_median"] = "far"
    median_min_valid: int = 3
    fov_deg: tuple[float, float] = (1., 1.)
    max_delay: int | None = 3
    frame_drop: tuple[float, float] = (0., .05)


def curriculum_strength(i: int) -> float:
    return min(i / 2000, .25 + (i - 500) / 4000) if i < 1500 else min(i / 3000, 1.)


def edge_pair(z, valid, threshold):
    """Choose the most distant valid four-neighbour of each clean pixel."""
    def maximum(x):
        return torch.maximum(F.max_pool2d(x, (1, 3), 1, (0, 1)),
                             F.max_pool2d(x, (3, 1), 1, (1, 0)))
    hi = maximum(z.masked_fill(~valid, -torch.inf))
    lo = -maximum((-z).masked_fill(~valid, -torch.inf))
    other = torch.where(hi - z > z - lo, hi, lo)
    edge = valid & ((other - z).abs() > threshold)
    return edge, torch.where(edge, other, z)


def median_fill(z, valid, minimum):
    padded = F.pad(z.masked_fill(~valid, torch.nan), (1,) * 4, value=torch.nan)
    windows = padded.unfold(1, 3, 1).unfold(2, 3, 1).flatten(-2)
    enough = windows.isfinite().sum(-1) >= minimum
    return torch.where(~valid & enough, windows.nanmedian(-1).values, z)


class DepthNoise:
    def __init__(self, cfg, n, device, crop):
        self.cfg = c = cfg
        for low, high in (c.edge_drop, c.flying, c.frame_drop):
            if not 0 <= low <= high <= 1:
                raise ValueError("Invalid depth probability range")
        if not (0 <= c.strength <= 1 and 0 <= c.blob_prob <= 1 and 0 <= c.max_holes <= 1
                and min(c.clean_fraction, c.light_fraction) >= 0
                and c.clean_fraction + c.light_fraction <= 1):
            raise ValueError("Invalid depth mixture or strength")
        if not (0 < c.scale[0] <= c.scale[1] and 1 <= c.blob_size[0] <= c.blob_size[1]
                and 1 <= c.blob_count[0] <= c.blob_count[1] and 1 <= c.median_min_valid <= 8
                and min(c.k, c.self_sigma, c.max_sigma, c.edge_threshold, c.edge_radius,
                        *c.fov_deg) >= 0 and (c.max_delay is None or c.max_delay >= 0)
                and c.invalid_fill in ("far", "local_median")):
            raise ValueError("Invalid depth noise parameters")
        self.previous = None
        self.rng = torch.Generator(device=device).manual_seed(c.seed)
        self.strength = 0. if c.curriculum else c.strength
        self.episode = torch.zeros(n, 9, device=device)
        self.s, self.scale, self.edge_p, self.fly_p, self.drop_p = (
            x[:, None, None] for x in self.episode[:, :5].unbind(1))
        self.fov = self.episode[:, 5:7]
        top, bottom, left, right = crop
        if c.blob_size[1] > min(36-top-bottom, 64-left-right) or c.blob_count[1] > (36-top-bottom)*(64-left-right):
            raise ValueError("Blob size or count exceeds the G1 crop")
        self.roi = (slice(None), slice(top, -bottom or None), slice(left, -right or None))
        size = torch.arange(c.blob_size[1], device=device)
        self.dy, self.dx = torch.cartesian_prod(size, size).T
        self.blob_ids = torch.arange(c.blob_count[1], device=device)

    def rand(self, *shape):
        return torch.rand(shape, device=self.episode.device, generator=self.rng)

    def reset(self, ids):
        c = self.cfg
        x = self.rand(self.episode[ids].shape[0], 9)
        group = x[:, 0]
        s = self.strength * ((group >= c.clean_fraction).float()
                            + (group >= c.clean_fraction + c.light_fraction).float()) * .5
        x[:, 0] = s
        for i, (low, high) in enumerate((c.scale, c.edge_drop, c.flying, c.frame_drop), 1):
            x[:, i] = low + (high - low) * x[:, i]
        x[:, 1] = 1 + (x[:, 1] - 1) * s
        x[:, 2:5] *= s[:, None]
        x[:, 5:7] = (2 * x[:, 5:7] - 1) * s[:, None]
        self.episode[ids] = x
        if self.previous is not None:
            with torch.inference_mode():
                self.previous[ids] = 0

    def delay(self, ids, original):
        if self.cfg.max_delay is None:
            return original
        x = self.episode[ids]
        return torch.where(x[:, 7] < x[:, 0], (x[:, 8] * (self.cfg.max_delay + 1)).long(), original)

    def blobs(self, valid):
        c = self.cfg
        n, h, w = valid.shape
        count = c.blob_count[1]
        r = self.rand(2, n, 1)
        num = c.blob_count[0] + (r[0] * (count - c.blob_count[0] + 1)).long()
        active = (r[1] < self.s[:, :, 0] * c.blob_prob) & (self.blob_ids < num)
        # Uniform anchors on valid ROI pixels; keep each rectangle inside the crop.
        anchors = self.rand(n, h*w).masked_fill(~valid.flatten(1), -1).topk(count).indices
        sizes = c.blob_size[0] + (self.rand(2, n, count, 1) * (c.blob_size[1]-c.blob_size[0]+1)).long()
        y = (anchors[..., None] // w).minimum(h - sizes[0]) + self.dy
        x = (anchors[..., None] % w).minimum(w - sizes[1]) + self.dx
        selected = active[..., None] & (self.dy < sizes[0]) & (self.dx < sizes[1])
        idx = torch.where(selected, y*w+x, h*w)
        mask = valid.new_zeros(n, h*w+1).scatter_(1, idx.flatten(1), True)
        return mask[:, :-1].view_as(valid) & valid

    def apply(self, z, valid, robot, far):
        c = self.cfg
        clean = torch.where(valid, z, 0.)
        noisy = clean * self.scale
        if c.k:
            sigma = (c.k * clean.square()).clamp_max(c.max_sigma)
            noisy = noisy + torch.randn(z.shape, device=z.device, generator=self.rng) * sigma * self.s
        if c.self_sigma:
            eps = torch.randn(z.shape, device=z.device, generator=self.rng)
            noisy = noisy + eps * (robot & valid) * self.s * c.self_sigma
        holes = torch.zeros_like(valid)
        if c.edge_drop[1] or c.flying[1]:
            edge, other = edge_pair(clean, valid, c.edge_threshold)
            if c.flying[1]:
                fly = edge & (self.rand(*z.shape) < self.fly_p)
                noisy = torch.where(fly, torch.lerp(clean, other, self.rand(*z.shape)), noisy)
            if c.edge_radius:
                r = c.edge_radius
                edge = valid & F.max_pool2d(edge.float(), 2*r+1, 1, r).bool()
            holes = edge & (self.rand(*z.shape) < self.edge_p)
        if c.blob_prob or c.edge_drop[1]:
            roi = holes[self.roi]
            # Reserve the budget for blobs first, then sample edge holes without raster bias.
            scores = self.rand(*roi.shape) * roi
            if c.blob_prob:
                scores += 2 * self.blobs(valid[self.roi])
            keep = scores.flatten(1).topk(int(c.max_holes * scores[0].numel()), sorted=False)
            roi.copy_(scores.flatten(1).zero_().scatter_(1, keep.indices, keep.values).view_as(roi) > 0)
        good = valid & ~holes
        out = torch.where(good, noisy.clamp(0., far), far)
        if c.invalid_fill == "local_median":
            out = torch.where(self.s > 0, median_fill(out, good, c.median_min_valid), out)
        return out, holes

    def hold(self, frame, history):
        if self.cfg.frame_drop[1]:
            if self.previous is not None:
                drop = (self.rand(len(frame)) < self.drop_p[:, 0, 0]) & (history.current_length > 0)
                frame = torch.where(drop[:, None, None, None], self.previous, frame)
            self.previous = frame.clone()
        return frame

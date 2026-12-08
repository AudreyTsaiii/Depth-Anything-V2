"""Depth evaluation metrics (owner: E, day 1-2 draft; C finalises on day 3).

Pure numpy so it can be imported from training code, notebooks, or scripts
without pulling in torch.

Conventions (agree with the whole team before day 4 config lock):
  * GT is depth in METRES. Pixels with gt <= min_depth, gt >= max_depth or
    non-finite are invalid and never enter any metric.
  * Depth Anything V2 (relative model) outputs affine-invariant DISPARITY
    (inverse depth up to scale + shift). For zero-shot / relative-depth eval we
    fit scale & shift per image in disparity space by least squares on valid
    pixels (same protocol as MiDaS / DA V1 / DA V2), then invert to depth.
  * Aggregation: "per_image" = compute metrics per image, then average.
    "dataset" = pool all valid pixels of the whole split, then compute once.
    Both are reported; the team must pick ONE as the headline number.
"""
from __future__ import annotations

import numpy as np

METRIC_KEYS = ["abs_rel", "sq_rel", "rmse", "rmse_log", "log10", "silog", "d1", "d2", "d3"]
LOWER_IS_BETTER = {"abs_rel", "sq_rel", "rmse", "rmse_log", "log10", "silog"}


# --------------------------------------------------------------------------- #
# masks
# --------------------------------------------------------------------------- #
def valid_mask(gt: np.ndarray, min_depth: float, max_depth: float, extra_mask: np.ndarray | None = None) -> np.ndarray:
    m = np.isfinite(gt) & (gt > min_depth) & (gt < max_depth)
    if extra_mask is not None:
        m &= extra_mask.astype(bool)
    return m


# --------------------------------------------------------------------------- #
# alignment
# --------------------------------------------------------------------------- #
def _lsq_scale_shift(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """argmin_{s,t} ||s*x + t - y||^2 (closed form)."""
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    a00 = np.dot(x, x)
    a01 = x.sum()
    a11 = float(x.size)
    b0 = np.dot(x, y)
    b1 = y.sum()
    det = a00 * a11 - a01 * a01
    if abs(det) < 1e-12:
        return 1.0, 0.0
    s = (a11 * b0 - a01 * b1) / det
    t = (-a01 * b0 + a00 * b1) / det
    return float(s), float(t)


def align_prediction(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
    pred_type: str = "disparity",
    align: str = "lsq_disp",
    min_depth: float = 1e-3,
    max_depth: float = 1e3,
) -> tuple[np.ndarray, dict]:
    """Turn a raw prediction into metric-comparable DEPTH.

    pred_type: "disparity" (DA V2 relative output) or "depth" (metric model / GT).
    align:
      lsq_disp  - scale+shift LSQ in disparity space (default for relative model)
      lsq_depth - scale+shift LSQ in depth space
      median    - median scaling in depth space (scale only)
      none      - no alignment (metric-depth models)
    Returns (depth_pred, info) where info has the fitted scale/shift.
    """
    pred = pred.astype(np.float64)
    gt = gt.astype(np.float64)
    info = {"scale": 1.0, "shift": 0.0}

    if align == "lsq_disp":
        disp = pred if pred_type == "disparity" else 1.0 / np.clip(pred, 1e-8, None)
        gt_disp = 1.0 / gt[mask]
        s, t = _lsq_scale_shift(disp[mask], gt_disp)
        disp_aligned = s * disp + t
        # clamp disparity so that depth stays inside the evaluation range
        disp_aligned = np.clip(disp_aligned, 1.0 / max_depth, 1.0 / min_depth)
        depth = 1.0 / disp_aligned
        info.update(scale=s, shift=t)
    else:
        depth = pred if pred_type == "depth" else 1.0 / np.clip(pred, 1e-8, None)
        if align == "lsq_depth":
            s, t = _lsq_scale_shift(depth[mask], gt[mask])
            depth = s * depth + t
            info.update(scale=s, shift=t)
        elif align == "median":
            s = float(np.median(gt[mask]) / max(np.median(depth[mask]), 1e-12))
            depth = s * depth
            info.update(scale=s)
        elif align != "none":
            raise ValueError(f"unknown align mode: {align}")
        depth = np.clip(depth, min_depth, max_depth)
    return depth, info


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def _sums(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Additive statistics so per-image and dataset-level results share code."""
    pred = pred.astype(np.float64)
    gt = gt.astype(np.float64)
    thresh = np.maximum(gt / pred, pred / gt)
    diff = pred - gt
    dlog = np.log(pred) - np.log(gt)
    return {
        "n": float(gt.size),
        "abs_rel": np.sum(np.abs(diff) / gt),
        "sq_rel": np.sum(diff ** 2 / gt),
        "sq": np.sum(diff ** 2),
        "sq_log": np.sum(dlog ** 2),
        "log": np.sum(dlog),
        "log10": np.sum(np.abs(np.log10(pred) - np.log10(gt))),
        "d1": np.sum(thresh < 1.25),
        "d2": np.sum(thresh < 1.25 ** 2),
        "d3": np.sum(thresh < 1.25 ** 3),
    }


def _finalize(s: dict) -> dict:
    n = s["n"]
    if n == 0:
        return {k: float("nan") for k in METRIC_KEYS}
    mean_sq_log = s["sq_log"] / n
    mean_log = s["log"] / n
    return {
        "abs_rel": s["abs_rel"] / n,
        "sq_rel": s["sq_rel"] / n,
        "rmse": np.sqrt(s["sq"] / n),
        "rmse_log": np.sqrt(mean_sq_log),
        "log10": s["log10"] / n,
        # scale-invariant log error (Eigen et al.), lambda = 0.5, x100 is NOT applied
        "silog": float(np.sqrt(max(mean_sq_log - 0.5 * mean_log ** 2, 0.0))),
        "d1": s["d1"] / n,
        "d2": s["d2"] / n,
        "d3": s["d3"] / n,
    }


def compute_metrics(pred_depth: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict:
    """Metrics for ONE image on valid pixels. pred_depth must already be aligned depth."""
    assert pred_depth.shape == gt.shape == mask.shape, (pred_depth.shape, gt.shape, mask.shape)
    return {k: float(v) for k, v in _finalize(_sums(pred_depth[mask], gt[mask])).items()}


class MetricAccumulator:
    """Collects both per-image and dataset-level (pixel-pooled) results."""

    def __init__(self):
        self.per_image: list[dict] = []
        self._pooled = None

    def update(self, name: str, pred_depth: np.ndarray, gt: np.ndarray, mask: np.ndarray, extra: dict | None = None):
        s = _sums(pred_depth[mask], gt[mask])
        if self._pooled is None:
            self._pooled = {k: 0.0 for k in s}
        for k, v in s.items():
            self._pooled[k] += float(v)
        row = {"name": name, "n_valid": int(s["n"])}
        row.update({k: float(v) for k, v in _finalize(s).items()})
        if extra:
            row.update(extra)
        self.per_image.append(row)
        return row

    def summary(self) -> dict:
        rows = [r for r in self.per_image if r["n_valid"] > 0]
        per_img = {k: float(np.mean([r[k] for r in rows])) if rows else float("nan") for k in METRIC_KEYS}
        dataset = {k: float(v) for k, v in _finalize(self._pooled).items()} if self._pooled else {}
        return {
            "num_images": len(self.per_image),
            "num_images_with_valid_px": len(rows),
            "per_image": per_img,
            "dataset": dataset,
        }

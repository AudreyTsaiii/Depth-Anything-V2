"""Why does the edge loss not help on FLSea? Reads saved val predictions only, no training. Owner: A.

Run from the repo root. Missing runs are skipped, nothing in outputs/ is changed:

  python analysis/a_diag.py --root <FLSea data root>            (writes outputs/a_figs/)

  diag_edges.png   left : how steep each prediction is at increasing distance from a GT depth boundary
                   right: how strong the RGB contours are at the same distances
  diag_edges.csv   the same curves as numbers

Reading it:
  left   a curve flatter than zero-shot at distance 0 = training blurred the boundaries
  right  a clear peak at 0 = GT boundaries sit on visible contours; no peak = they do not, so the
         edge term pulls the prediction towards places where the image shows no edge
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from analysis.a_figs import INK, MUTED, PRESET, aligned_depth, plt  # noqa: E402
from analysis.edge_metrics import boundaries, dist_to, normalize  # noqa: E402
from evaluation.datasets import read_depth_m, read_list, read_rgb_bgr  # noqa: E402
from evaluation.evaluate import sample_key  # noqa: E402
from evaluation.metrics import valid_mask  # noqa: E402

RUNS = [("A_zeroshot", "Zero-shot", MUTED), ("A_L1_ssi", "L1: $L_{ssi}$", "#257de0"),
        ("A_L2_ssi_gm", "L2: + $L_{gm}$", "#f47230"), ("A_L3_edge", "L3: + $L_{edge}$", "#00b894")]
CANNY = (0.05, 0.15, 1.5)  # same as analysis.edge_metrics
SIGMA = 1.5
MAXD = 20      # px, distance range of the curves
SHIFTS = range(-12, 13, 2)


def slope(x: np.ndarray) -> np.ndarray:
    """Gradient magnitude per px after the same blur that the boundary metric uses."""
    x = cv2.GaussianBlur(x.astype(np.float32), (0, 0), SIGMA)
    return np.hypot(cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3)) / 8


def profile(g: np.ndarray, d: np.ndarray, ok: np.ndarray) -> np.ndarray:
    b = np.rint(d[ok]).astype(int)
    keep = b <= MAXD
    n = np.bincount(b[keep], minlength=MAXD + 1)
    s = np.bincount(b[keep], weights=g[ok][keep], minlength=MAXD + 1)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="outputs/a_figs")
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--list", default="splits/val.txt")
    ap.add_argument("--n", type=int, default=300, help="val frames, evenly spaced")
    a = ap.parse_args()
    outputs, out = Path(a.outputs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pairs = read_list(a.list, a.root)
    pairs = [pairs[i] for i in np.unique(np.linspace(0, len(pairs) - 1, min(a.n, len(pairs))).round().astype(int))]
    runs = [r for r in RUNS if (outputs / r[0] / "edge_val" / "edge_metrics.json").exists()]
    print("runs:", ", ".join(r[0] for r in runs) or "none yet")

    curves = {k: [] for k in ["GT", "RGB"] + [r[0] for r in runs]}
    none = {r[0]: 0 for r in runs}
    shift_map, used = np.zeros((len(SHIFTS), len(SHIFTS))), 0
    for i, (rgb_p, gt_p) in enumerate(pairs):
        gt = read_depth_m(gt_p, PRESET)
        m = valid_mask(gt, PRESET.min_depth, PRESET.max_depth)
        if m.sum() < 100:
            continue
        gt_n = normalize(np.where(m, 1.0 / np.where(m, gt, 1.0), 0.0), m)
        e = boundaries(gt_n, m, *CANNY)
        if e.sum() < 50:
            continue
        used += 1
        d = dist_to(e)
        ok = cv2.erode(m.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool)  # no blur across GT holes
        curves["GT"].append(profile(slope(gt_n), d, ok))
        gray = cv2.cvtColor(read_rgb_bgr(rgb_p), cv2.COLOR_BGR2GRAY)
        if gray.shape != gt.shape:
            gray = cv2.resize(gray, gt.shape[::-1], interpolation=cv2.INTER_AREA)
        g = slope(gray)
        g = g / max(float(g[ok].mean()) if ok.any() else 1.0, 1e-6)  # 1 = average contour strength of the frame
        curves["RGB"].append(profile(g, d, ok))
        y, x = np.nonzero(e)
        H, W = gt.shape
        for r, dy in enumerate(SHIFTS):
            for c, dx in enumerate(SHIFTS):
                shift_map[r, c] += g[np.clip(y + dy, 0, H - 1), np.clip(x + dx, 0, W - 1)].mean()
        key = sample_key(rgb_p, a.root)
        for name, *_ in runs:
            depth = aligned_depth(outputs / name / "eval_val" / "pred", key, gt, m)
            p_n = normalize(np.where(m, 1.0 / np.clip(depth, 1e-8, None), 0.0), m)
            curves[name].append(profile(slope(p_n), d, ok))
            none[name] += not boundaries(p_n, m, *CANNY).any()
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(pairs)}")
    if not used:
        raise SystemExit("no val frame has enough GT boundary pixels")
    mean = {k: np.nanmean(np.array(v), axis=0) for k, v in curves.items() if v}

    print(f"\n{used} val frames with GT boundaries")
    print("steepness at a GT boundary (GT = 100%) and frames where no boundary is predicted at all")
    for name, label, _ in runs:
        print(f"  {name:<14} {100 * mean[name][0] / mean['GT'][0]:5.1f}%   no boundary: {100 * none[name] / used:5.1f}% of frames")
    rgb = mean["RGB"]
    print(f"RGB contour strength: {rgb[0]:.2f} on GT boundaries, {np.nanmean(rgb[10:]):.2f} at 10-{MAXD} px "
          f"(1 = frame average)")
    r, c = np.unravel_index(shift_map.argmax(), shift_map.shape)
    mid = len(SHIFTS) // 2
    print(f"GT boundaries match RGB contours best when moved by dx={SHIFTS[c]:+d}, dy={SHIFTS[r]:+d} px: "
          f"{shift_map[r, c] / used:.2f} vs {shift_map[mid, mid] / used:.2f} unmoved")

    with open(out / "diag_edges.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["distance_px"] + list(mean))
        w.writerows([[k] + [f"{mean[c][k]:.5f}" for c in mean] for k in range(MAXD + 1)])

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6), layout="constrained")
    fig.get_layout_engine().set(wspace=0.08)
    xs = np.arange(MAXD + 1)
    ax[0].plot(xs, mean["GT"], color=INK, lw=2, ls=(0, (4, 2)), label="GT")
    for name, label, col in runs:
        ax[0].plot(xs, mean[name], color=col, lw=2, label=label)
    ax[0].set_title("Depth steepness near GT boundaries")
    ax[0].set_ylabel("Normalised disparity change per px")
    ax[0].legend(frameon=False)
    ax[1].plot(xs, rgb, color=INK, lw=2)
    ax[1].axhline(1, color=MUTED, lw=1, ls=(0, (2, 2)))
    ax[1].annotate("frame average", (MAXD, 1), xytext=(0, 5), textcoords="offset points", ha="right", color=MUTED, fontsize=13)
    ax[1].set_title("RGB contour strength near GT boundaries")
    ax[1].set_ylabel("Relative to frame average")
    for q in ax:
        q.set_xlabel("Distance to GT depth boundary (px)")
        q.set_xlim(0, MAXD); q.set_xticks(range(0, MAXD + 1, 5))
        q.set_ylim(0, None)
        q.grid(axis="x", visible=False)
    fig.savefig(out / "diag_edges.png")
    print(f"-> {out / 'diag_edges.png'}")


if __name__ == "__main__":
    main()

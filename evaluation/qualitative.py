"""Day 1 (E): qualitative comparison figure tool.

One row per sample:  RGB | GT | method_1 | method_2 | ... | |err| of last method
* All predictions are aligned to GT with the SAME protocol as the metrics
  (evaluation.metrics.align_prediction), so pictures and numbers agree.
* Depth colour range is fixed PER ROW from GT (2nd-98th percentile of valid px)
  so every method in a row is on the same scale. Invalid GT is grey.
* Each prediction panel is titled with that image's AbsRel.

The 4-6 fixed samples for the report are chosen on day 3 and saved to
evaluation/qual_samples.txt (same list-file format); every teammate must use
that file so all figures in the report show the same images.

python -m evaluation.qualitative --list evaluation/qual_samples.txt --data-root D:/data/C3VD \
    --preset c3vd --method "Zero-shot=outputs/zeroshot_vits_518/pred" \
    --method "FT baseline=outputs/baseline_392/pred" --out figs/qual_zeroshot_vs_ft.png
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from evaluation.datasets import PRESETS, read_depth_m, read_list, read_rgb_bgr  # noqa: E402
from evaluation.evaluate import resize_to, sample_key  # noqa: E402
from evaluation.metrics import align_prediction, compute_metrics, valid_mask  # noqa: E402

DEPTH_CMAP = "Spectral_r"     # plotted on DEPTH: near = blue, far = red. Keep fixed for the whole report.
ERR_CMAP = "magma"


def parse_methods(specs):
    out = []
    for s in specs:
        name, path = s.split("=", 1)
        out.append((name, path))
    return out


def make_figure(pairs, data_root, preset, methods, pred_type="disparity", align="lsq_disp",
                err_max_rel=0.3, out="qual.png", dpi=150):
    n_rows = len(pairs)
    n_cols = 2 + len(methods) + 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 2.2 * n_rows + 0.4), squeeze=False,
                             layout="constrained")
    cmap = matplotlib.colormaps[DEPTH_CMAP].copy()
    cmap.set_bad("lightgrey")
    err_cmap = matplotlib.colormaps[ERR_CMAP].copy()
    err_cmap.set_bad("lightgrey")

    for r, (rgb_path, gt_path) in enumerate(pairs):
        key = sample_key(rgb_path, data_root)
        rgb = read_rgb_bgr(rgb_path)[..., ::-1]
        gt = read_depth_m(gt_path, preset)
        m = valid_mask(gt, preset.min_depth, preset.max_depth)
        vmin, vmax = np.percentile(gt[m], [2, 98]) if m.any() else (preset.min_depth, preset.max_depth)

        axes[r, 0].imshow(rgb)
        axes[r, 0].set_ylabel(key[-28:], fontsize=7)
        axes[r, 1].imshow(np.ma.masked_where(~m, gt), cmap=cmap, vmin=vmin, vmax=vmax)

        last_err = None
        for c, (name, pred_dir) in enumerate(methods):
            pred = resize_to(np.load(os.path.join(pred_dir, key + ".npy")).astype(np.float32), gt.shape)
            depth, _ = align_prediction(pred, gt, m, pred_type, align, preset.min_depth, preset.max_depth)
            met = compute_metrics(depth, gt, m)
            axes[r, 2 + c].imshow(depth, cmap=cmap, vmin=vmin, vmax=vmax)
            axes[r, 2 + c].set_title(f"AbsRel {met['abs_rel']:.3f}", fontsize=7)
            last_err = np.ma.masked_where(~m, np.abs(depth - gt) / np.where(m, gt, 1.0))
        if last_err is not None:
            im = axes[r, -1].imshow(last_err, cmap=err_cmap, vmin=0, vmax=err_max_rel)

    titles = ["RGB", "GT"] + [n for n, _ in methods] + [f"|err|/gt ({methods[-1][0]})" if methods else "err"]
    for c, t in enumerate(titles):
        axes[0, c].set_title(t + ("\n" + axes[0, c].get_title() if axes[0, c].get_title() else ""),
                             fontsize=8, weight="bold")
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    if methods:
        fig.colorbar(im, ax=axes[:, -1].tolist(), fraction=0.04, pad=0.02)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list", required=True, help="list file of the fixed qualitative samples")
    p.add_argument("--data-root", default="")
    p.add_argument("--preset", default="flsea", choices=list(PRESETS))
    p.add_argument("--method", action="append", default=[], help='"Name=pred_dir", repeatable, left->right')
    p.add_argument("--pred-type", default="disparity", choices=["disparity", "depth"])
    p.add_argument("--align", default="lsq_disp", choices=["lsq_disp", "lsq_depth", "median", "none"])
    p.add_argument("--err-max", type=float, default=0.3, help="colour cap for relative error map")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    pairs = read_list(a.list, a.data_root)
    print(make_figure(pairs, a.data_root, PRESETS[a.preset], parse_methods(a.method), a.pred_type, a.align, a.err_max, a.out))


if __name__ == "__main__":
    main()

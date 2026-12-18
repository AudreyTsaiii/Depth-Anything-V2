"""Figures and tables for the Loss section (slides 17-20), owner: A.

Run from the repo root. Reads outputs/A_*/ (training runs, eval_val / eval_qual predictions and
edge_val metrics, see losses/README.md section 8) and never changes them. Missing runs are
reported as "pending" and skipped, so it can be run any time.

  python analysis/a_figs.py --root <FLSea data root>            (writes outputs/a_figs/)

  results.csv / results.md   slide 18 ablation table (mean +- std when several seeds exist)
  evidence_bar.png           slide 17: error on depth edges vs flat regions
  evidence_maps.png          slide 17: RGB | GT depth | GT edge band | error map of one val frame
  sensitivity.png            slide 19: w_edge and w_gm against overall and edge-band AbsRel
  zoom_<k>.png               slide 20: one fixed sample (E's list), every loss, zoomed on an edge
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analysis.edge_metrics import dilate, edges, normalize  # noqa: E402
from evaluation.datasets import PRESETS, read_depth_m, read_list, read_rgb_bgr  # noqa: E402
from evaluation.evaluate import resize_to, sample_key  # noqa: E402
from evaluation.metrics import align_prediction, compute_metrics, valid_mask  # noqa: E402
from evaluation.qualitative import DEPTH_CMAP, ERR_CMAP  # noqa: E402

PRESET = PRESETS["flsea"]
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
SEED_NOISE = 0.005  # D's 392 sweep: single-seed AbsRel gaps below this are not read as real

RUNS = [  # run name, label in the table
    ("A_zeroshot", "Zero-shot"),
    ("A_L1_ssi", "L1: Lssi"),
    ("A_L2_ssi_gm", "L2: Lssi + 2 Lgm (paper)"),
    ("A_L3_edge", "L3: L2 + 1 Ledge (GT edges)"),
    ("A_L3b_iedge", "L3b: L2 + 1 Ledge (image edges)"),
    ("A_we05", "L3 with w_edge = 0.5"),
    ("A_we2", "L3 with w_edge = 2"),
    ("A_wgm1", "L2 with w_gm = 1"),
    ("A_wgm4", "L2 with w_gm = 4"),
]
COLS = [("abs_rel", "AbsRel", 4), ("rmse", "RMSE (m)", 4), ("d1", "delta1", 4), ("abs_rel_edge", "AbsRel edge", 4),
        ("abs_rel_flat", "AbsRel flat", 4), ("dbe_acc", "DBE acc (px)", 2), ("dbe_comp", "DBE comp (px)", 2)]

plt.rcParams.update({
    "font.family": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 15, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": "#c9c9c9", "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "savefig.dpi": 200, "figure.facecolor": "white"})


def load_run(outputs: Path, name: str) -> dict | None:
    p = outputs / name / "edge_val" / "edge_metrics.json"
    return json.loads(p.read_text(encoding="utf-8"))["per_image"] if p.exists() else None


def seeds_of(outputs: Path, name: str) -> list[dict]:
    return [r for r in (load_run(outputs, name + s) for s in ("", "_s1", "_s2")) if r]


# ------------------------------------------------------------------ slide 18
def table(outputs: Path, out: Path):
    head = ["Loss", "seeds"] + [c[1] for c in COLS]
    rows = []
    for name, label in RUNS:
        rs = seeds_of(outputs, name)
        if not rs:
            rows.append([label, "pending"] + [""] * len(COLS))
            continue
        cells = []
        for k, _, nd in COLS:
            v = np.array([r[k] for r in rs], float)
            v = v[np.isfinite(v)]  # DBE acc is undefined when a run predicts no boundary at all
            cells.append("n/a" if not len(v) else f"{v.mean():.{nd}f}" + (f" ± {v.std(ddof=1):.{nd}f}" if len(v) > 1 else ""))
        rows.append([label, str(len(rs))] + cells)
    with open(out / "results.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([head] + rows)
    md = ["| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head)] + rows]
    (out / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    for r in [head] + rows:
        print("  " + r[0].ljust(34) + r[1].ljust(9) + "  ".join(c.ljust(15) for c in r[2:]))


# ------------------------------------------------------------------ slide 17
def per_image(outputs: Path, name: str) -> list[dict]:
    p = outputs / name / "edge_val" / "edge_per_image.csv"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [{k: (v if k in ("name", "seq") else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]


def evidence_bar(outputs: Path, out: Path):
    todo = [(n, l) for n, l in (("A_zeroshot", "Zero-shot"), ("A_L2_ssi_gm", "Fine-tuned (L2)")) if load_run(outputs, n)]
    if not todo:
        print("  evidence_bar: pending (needs A_zeroshot or A_L2_ssi_gm)")
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
    w, gap = 0.26, 0.015
    for i, (n, _) in enumerate(todo):
        r = load_run(outputs, n)
        for dx, key, col, lab in ((-(w + gap) / 2, "abs_rel_edge", ORANGE, "Depth edges"),
                                  ((w + gap) / 2, "abs_rel_flat", BLUE, "Flat regions")):
            ax.bar(i + dx, r[key], w, color=col, label=lab if i == 0 else None)
            ax.text(i + dx, r[key], f"{r[key]:.3f}", ha="center", va="bottom", fontsize=15)
        rows = [x for x in per_image(outputs, n) if np.isfinite(x["abs_rel_edge"])]
        share = sum(x["edge_frac"] * x["abs_rel_edge"] for x in rows) / sum(x["abs_rel"] for x in rows)
        frac = np.mean([x["edge_frac"] for x in rows])
        print(f"  {n}: edges = {100 * frac:.1f}% of valid pixels, {100 * share:.1f}% of total AbsRel; "
              f"edge/flat error = {r['abs_rel_edge'] / r['abs_rel_flat']:.2f}x")
    ax.set_xticks(range(len(todo)), [l for _, l in todo], color=INK)
    ax.set_xlim(-0.6, len(todo) - 0.4)
    ax.margins(y=0.15)
    ax.set_ylabel("AbsRel on val (lower is better)")
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(out / "evidence_bar.png")
    plt.close(fig)


def aligned_depth(pred_dir: Path, key: str, gt, m):
    pred = resize_to(np.load(pred_dir / f"{key}.npy").astype(np.float32), gt.shape)
    return align_prediction(pred, gt, m, "disparity", "lsq_disp", PRESET.min_depth, PRESET.max_depth)[0]


def gt_band(gt, m, tau, r):
    return dilate(edges(normalize(np.where(m, 1.0 / np.where(m, gt, 1.0), 0.0), m), m, tau), r) & m


def cmaps():
    d, e = matplotlib.colormaps[DEPTH_CMAP].copy(), matplotlib.colormaps[ERR_CMAP].copy()
    d.set_bad("lightgrey"); e.set_bad("lightgrey")
    return d, e


def evidence_maps(outputs: Path, root: str, val_list: str, out: Path, mtau: float, frame: str | None):
    name = next((n for n in ("A_L2_ssi_gm", "A_zeroshot") if per_image(outputs, n)), None)
    if name is None:
        print("  evidence_maps: pending")
        return
    rows = [r for r in per_image(outputs, name) if np.isfinite(r["abs_rel_edge"])]
    if frame:
        key = next(r["name"] for r in rows if frame in r["name"])
    else:  # a typical frame, not the worst one: median edge/flat ratio among frames with enough edges
        big = [r for r in rows if r["edge_frac"] >= np.median([x["edge_frac"] for x in rows])]
        big.sort(key=lambda r: r["abs_rel_edge"] / max(r["abs_rel_flat"], 1e-6))
        key = big[len(big) // 2]["name"]
    rgb_p, gt_p = next(p for p in read_list(val_list, root) if sample_key(p[0], root) == key)
    gt = read_depth_m(gt_p, PRESET)
    m = valid_mask(gt, PRESET.min_depth, PRESET.max_depth)
    depth = aligned_depth(outputs / name / "eval_val" / "pred", key, gt, m)
    dc, ec = cmaps()
    rgb = read_rgb_bgr(rgb_p)[..., ::-1]
    over = (0.45 * rgb + 0.55 * 255).astype(np.uint8)
    over[gt_band(gt, m, mtau, 2)] = [int(ORANGE[i:i + 2], 16) for i in (1, 3, 5)]
    fig, ax = plt.subplots(1, 4, figsize=(16, 2.9), layout="constrained")
    fig.get_layout_engine().set(wspace=0.05)
    lo, hi = np.percentile(gt[m], [2, 98])
    ax[0].imshow(rgb); ax[0].set_title("RGB")
    im1 = ax[1].imshow(np.ma.masked_where(~m, gt), cmap=dc, vmin=lo, vmax=hi); ax[1].set_title("GT depth (m)")
    ax[2].imshow(over); ax[2].set_title("GT edge band")
    im3 = ax[3].imshow(np.ma.masked_where(~m, np.abs(depth - gt) / np.where(m, gt, 1)), cmap=ec, vmin=0, vmax=0.3)
    ax[3].set_title("Relative error, " + ("L2" if "L2" in name else "zero-shot"))
    for a in ax:
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for s in a.spines.values():
            s.set_visible(False)
    fig.colorbar(im1, ax=ax[1], fraction=0.035); fig.colorbar(im3, ax=ax[3], fraction=0.035)
    fig.savefig(out / "evidence_maps.png")
    plt.close(fig)
    print(f"  evidence_maps: frame {key}")


# ------------------------------------------------------------------ slide 19
def sensitivity(outputs: Path, out: Path):
    sweeps = [("Edge weight $w_{edge}$  ($w_{gm}=2$)", [(0, "A_L2_ssi_gm"), (.5, "A_we05"), (1, "A_L3_edge"), (2, "A_we2")]),
              ("Gradient weight $w_{gm}$  ($w_{edge}=0$)", [(0, "A_L1_ssi"), (1, "A_wgm1"), (2, "A_L2_ssi_gm"), (4, "A_wgm4")])]
    base = seeds_of(outputs, "A_L2_ssi_gm")
    if not base:
        print("  sensitivity: pending")
        return
    # the noise band sits on the mean of L2's seeds, not on seed 0 alone (seed 0 of L2 was the lowest of three)
    centre = float(np.mean([b["abs_rel"] for b in base]))
    rows = (("abs_rel", "AbsRel, all pixels"), ("abs_rel_edge", "AbsRel, depth edges"),
            ("dbe_comp", "DBE comp (px, cap 10)"))
    fig, axes = plt.subplots(len(rows), 2, figsize=(11, 8.6), layout="constrained", sharex="col", sharey="row")
    for c, (xlabel, pts) in enumerate(sweeps):
        for r, (key, ylabel) in enumerate(rows):
            ax = axes[r, c]
            have = [(x, load_run(outputs, n)[key], n) for x, n in pts if load_run(outputs, n)]
            if r == 0:
                ax.axhspan(centre - SEED_NOISE, centre + SEED_NOISE, color="#ededed", lw=0, zorder=0,
                           label=f"L2 mean of {len(base)} seeds ± {SEED_NOISE} (single-seed noise)")
            ax.plot([h[0] for h in have], [h[1] for h in have], color=BLUE, lw=2, marker="o", ms=9, mec="white", mew=2,
                    solid_capstyle="round", label="seed 0", zorder=3)
            extra = [(x, s[key]) for x, _, n in have for s in seeds_of(outputs, n)[1:]]
            if extra:
                # under the seed-0 line: at w_edge = 1 a hollow seed sat on top of seed 0 (0.0804 vs 0.0802) and hid it
                ax.scatter(*zip(*extra), s=46, facecolor="white", edgecolor=BLUE, lw=1.6, label="other seeds", zorder=2)
            ax.margins(y=0.2)
            ax.tick_params(length=0)
            ax.grid(axis="x", visible=False)
            if c == 0:
                ax.set_ylabel(ylabel)
            if r == len(rows) - 1:
                ax.set_xlabel(xlabel)
                ax.set_xticks([p[0] for p in pts], [f"{p[0]:g}" for p in pts])
    fig.align_ylabels(axes[:, 0])
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncols=3, frameon=False)
    fig.savefig(out / "sensitivity.png")
    plt.close(fig)
    print("  sensitivity: done" + ("" if all(load_run(outputs, n) for _, p in sweeps for _, n in p) else " (some runs pending)"))


# ------------------------------------------------------------------ slide 20
def pick_crop(gt, m, mtau, size):
    """Window with the most GT depth edges; uses GT only, so no method is favoured."""
    band = gt_band(gt, m, mtau, 0).astype(np.float32)
    k = (size, size)
    n_edge = cv2.boxFilter(band, -1, k, normalize=False, borderType=cv2.BORDER_CONSTANT)
    ok = cv2.boxFilter(m.astype(np.float32), -1, k, normalize=True, borderType=cv2.BORDER_CONSTANT)
    h = size // 2
    score = np.where(ok > 0.85, n_edge, n_edge * 0.1)[h:-h, h:-h]
    y, x = np.unravel_index(int(score.argmax()), score.shape)
    return y, x


def zoom(outputs: Path, root: str, qual_list: str, out: Path, mtau: float, size: int):
    if not qual_list or not os.path.exists(qual_list):
        print("  zoom: no --qual-list")
        return
    methods = [("Zero-shot", "A_zeroshot"), ("L1: $L_{ssi}$", "A_L1_ssi"), ("L2: $+L_{gm}$", "A_L2_ssi_gm"),
               ("L3: $+L_{edge}$", "A_L3_edge")]
    methods = [(t, outputs / n / "eval_qual" / "pred") for t, n in methods if (outputs / n / "eval_qual" / "pred").exists()]
    if not methods:
        print("  zoom: pending (no eval_qual predictions)")
        return
    dc, _ = cmaps()
    for k, (rgb_p, gt_p) in enumerate(read_list(qual_list, root), 1):
        key = sample_key(rgb_p, root)
        gt = read_depth_m(gt_p, PRESET)
        m = valid_mask(gt, PRESET.min_depth, PRESET.max_depth)
        rgb = read_rgb_bgr(rgb_p)[..., ::-1]
        sz = min(size, min(gt.shape) // 2)
        y, x = pick_crop(gt, m, mtau, sz)
        win = (slice(y, y + sz), slice(x, x + sz))
        gt_m = np.ma.masked_where(~m, gt)
        panels = [("RGB", rgb, None), ("GT", gt_m, None)]
        for t, d in methods:
            dep = aligned_depth(d, key, gt, m)
            wm = np.zeros_like(m); wm[win] = m[win]
            panels.append((t, dep, (compute_metrics(dep, gt, m)["abs_rel"], compute_metrics(dep, gt, wm)["abs_rel"])))
        full = np.percentile(gt[m], [2, 98])
        crop = np.percentile(gt[win][m[win]], [2, 98]) if m[win].any() else full
        asp = gt.shape[0] / gt.shape[1]
        fig, ax = plt.subplots(2, len(panels), figsize=(2.9 * len(panels), 2.9 * (1 + asp) + 0.9), layout="constrained",
                               gridspec_kw={"height_ratios": [asp, 1]})
        for c, (t, img, score) in enumerate(panels):
            for r, (view, rng) in enumerate(((img, full), (img[win], crop))):
                kw = {} if img.ndim == 3 else dict(cmap=dc, vmin=rng[0], vmax=rng[1])
                ax[r, c].imshow(view, **kw)
                ax[r, c].set_xticks([]); ax[r, c].set_yticks([]); ax[r, c].grid(False)
                for s in ax[r, c].spines.values():
                    s.set_visible(False)
                if score:
                    ax[r, c].set_xlabel(f"AbsRel {score[r]:.3f}", fontsize=13)
            ax[0, c].set_title(t)
            ax[0, c].add_patch(plt.Rectangle((x, y), sz, sz, fill=False, ec="white", lw=3.5))
            ax[0, c].add_patch(plt.Rectangle((x, y), sz, sz, fill=False, ec=INK, lw=1.5))
        fig.savefig(out / f"zoom_{k}.png")
        plt.close(fig)
    print(f"  zoom: {k} samples, {len(methods)} methods")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="FLSea data root")
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--out", default="outputs/a_figs")
    p.add_argument("--val-list", default="splits/val.txt")
    p.add_argument("--qual-list", default="evaluation/qual_samples.txt", help="E's fixed samples for slide 20")
    p.add_argument("--mtau", type=float, default=0.03, help="same --tau as given to analysis.edge_metrics")
    p.add_argument("--frame", help="val timestamp for evidence_maps (default: a typical frame)")
    p.add_argument("--crop", type=int, default=200, help="zoom window in px")
    a = p.parse_args()
    outputs, out = Path(a.outputs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print("[slide 18] results"); table(outputs, out)
    print("[slide 17] evidence"); evidence_bar(outputs, out)
    evidence_maps(outputs, a.root, a.val_list, out, a.mtau, a.frame)
    print("[slide 19] sensitivity"); sensitivity(outputs, out)
    print("[slide 20] zoom"); zoom(outputs, a.root, a.qual_list, out, a.mtau, a.crop)
    print(f"-> {out.resolve()}")


if __name__ == "__main__":
    main()

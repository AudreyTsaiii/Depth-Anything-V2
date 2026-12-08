"""Day 2 handoff gate for the evaluation script (E -> C).

Checklist items verified here:
  1. GT fed as prediction  -> AbsRel = 0, delta1 = 1   (depth/none and disparity/lsq_disp)
  2. Invalid pixels are really excluded (garbage in invalid region does not change metrics)
  3. "per_image" vs "dataset" aggregation are both computed and can differ
     (so the team must decide which one is the headline number)
Plus: affine-transformed disparity is recovered exactly by lsq_disp.

Runs on synthetic data by default. With --list/--data-root/--preset it also
runs check 1 on real GT files (first --n samples).

python -m evaluation.sanity_check
python -m evaluation.sanity_check --list splits/test.txt --data-root D:/data/C3VD --preset c3vd
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from evaluation.datasets import PRESETS, read_depth_m, read_list
from evaluation.metrics import MetricAccumulator, align_prediction, compute_metrics, valid_mask

TOL = 1e-6
_failed = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        _failed.append(name)


def synthetic_gt(rng, h=120, w=160, lo=0.01, hi=0.09, invalid_frac=0.15):
    yy, xx = np.mgrid[0:h, 0:w]
    gt = lo + (hi - lo) * (0.5 + 0.5 * np.sin(xx / 17.0) * np.cos(yy / 23.0))
    gt = gt.astype(np.float32)
    inv = rng.random((h, w)) < invalid_frac
    gt[inv] = 0.0                     # invalid marker
    gt[:5, :] = np.nan                # non-finite rows
    return gt


def run_synthetic():
    rng = np.random.default_rng(0)
    min_d, max_d = 1e-4, 0.1
    gt = synthetic_gt(rng)
    m = valid_mask(gt, min_d, max_d)
    check("mask excludes 0 / nan", (not m[:5].any()) and (not m[gt == 0].any()), f"valid={m.mean():.3f}")

    # 1a. GT as depth prediction, no alignment
    pred = np.nan_to_num(gt.copy(), nan=0.0)
    d, _ = align_prediction(pred, gt, m, "depth", "none", min_d, max_d)
    r = compute_metrics(d, gt, m)
    check("GT-as-pred depth/none: AbsRel==0", abs(r["abs_rel"]) < TOL, f"{r['abs_rel']:.2e}")
    check("GT-as-pred depth/none: d1==1", abs(r["d1"] - 1) < TOL, f"{r['d1']:.6f}")
    check("GT-as-pred depth/none: RMSE==0", r["rmse"] < TOL, f"{r['rmse']:.2e}")

    # 1b. GT disparity under an arbitrary affine map, lsq_disp should undo it
    disp = np.where(m, 1.0 / np.where(m, gt, 1.0), 0.0)
    disp_aff = 3.7 * disp + 12.0
    d, info = align_prediction(disp_aff, gt, m, "disparity", "lsq_disp", min_d, max_d)
    r = compute_metrics(d, gt, m)
    check("affine(GT disp) + lsq_disp: AbsRel~0", r["abs_rel"] < 1e-5, f"{r['abs_rel']:.2e} (s={info['scale']:.4f}, t={info['shift']:.3f})")
    check("affine(GT disp) + lsq_disp: d1==1", abs(r["d1"] - 1) < TOL)

    # 2. garbage in invalid pixels must not change anything
    noisy = disp_aff + rng.normal(0, 5, disp_aff.shape) * m          # some real error on valid px
    d1_, _ = align_prediction(noisy, gt, m, "disparity", "lsq_disp", min_d, max_d)
    base = compute_metrics(d1_, gt, m)
    garbage = noisy.copy()
    garbage[~m] = rng.uniform(-1e6, 1e6, (~m).sum())
    d2_, _ = align_prediction(garbage, gt, m, "disparity", "lsq_disp", min_d, max_d)
    after = compute_metrics(d2_, gt, m)
    same = all(abs(base[k] - after[k]) < 1e-9 for k in base)
    check("garbage in invalid px does not change metrics", same, f"AbsRel {base['abs_rel']:.4f} vs {after['abs_rel']:.4f}")
    check("noisy pred gives non-zero error (metrics not trivially 0)", base["abs_rel"] > 1e-3, f"{base['abs_rel']:.4f}")

    # 3. per-image vs dataset aggregation
    acc = MetricAccumulator()
    for i, (noise, inv) in enumerate([(0.02, 0.05), (0.30, 0.80)]):  # good img w/ many px, bad img w/ few px
        g = synthetic_gt(np.random.default_rng(10 + i), invalid_frac=inv)
        mm = valid_mask(g, min_d, max_d)
        p = np.where(mm, g, 1.0) * (1 + noise * np.random.default_rng(20 + i).standard_normal(g.shape))
        p = np.clip(p, min_d, max_d)
        acc.update(f"img{i}", p, g, mm)
    s = acc.summary()
    pi, ds = s["per_image"]["abs_rel"], s["dataset"]["abs_rel"]
    check("per_image and dataset aggregation both reported", np.isfinite(pi) and np.isfinite(ds),
          f"per_image AbsRel={pi:.4f} vs dataset AbsRel={ds:.4f} (differ => must agree on one)")


def run_real(list_file, data_root, preset_name, n):
    preset = PRESETS[preset_name]
    pairs = read_list(list_file, data_root)[:n]
    print(f"\n--- real GT check on {len(pairs)} samples, preset={preset_name} ({preset.note}) ---")
    for rgb, gt_path in pairs:
        gt = read_depth_m(gt_path, preset)
        m = valid_mask(gt, preset.min_depth, preset.max_depth)
        if m.sum() == 0:
            check(f"{gt_path}: has valid px", False)
            continue
        disp = np.where(m, 1.0 / np.where(m, gt, 1.0), 0.0)
        d, _ = align_prediction(disp, gt, m, "disparity", "lsq_disp", preset.min_depth, preset.max_depth)
        r = compute_metrics(d, gt, m)
        v = gt[m]
        check(f"{gt_path.split('/')[-1]}: GT-as-pred", r["abs_rel"] < 1e-5 and abs(r["d1"] - 1) < TOL,
              f"AbsRel={r['abs_rel']:.1e} d1={r['d1']:.4f} | valid={m.mean():.2%} range=[{v.min():.4f},{v.max():.4f}] m")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list")
    ap.add_argument("--data-root", default="")
    ap.add_argument("--preset", default="flsea", choices=list(PRESETS))
    ap.add_argument("--n", type=int, default=5)
    a = ap.parse_args()
    run_synthetic()
    if a.list:
        run_real(a.list, a.data_root, a.preset, a.n)
    print(f"\n{'ALL CHECKS PASSED' if not _failed else f'{len(_failed)} FAILED: {_failed}'}")
    sys.exit(1 if _failed else 0)

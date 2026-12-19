"""Simulation for the Loss section: what each loss does to a small structure whose exact
position the model cannot pin down. Owner: A. No data needed, about 3 min on a laptop GPU.

  python analysis/toy_edge.py                                   (writes outputs/a_figs/toy_edge.png)

Every training image has the same 16 px bump, but at a random position (Gaussian jitter,
sigma px). The prediction p is a free signal, the same for every image, so the plot shows
the best prediction each loss can reach; the network itself plays no part.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # repo root, for losses/

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from losses.depth_losses import edge_gradient_loss, edge_map, gradient_matching_loss, ssi_loss  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
LOSSES = [("L1: $L_{ssi}$", 0, 0, "#257de0", "-"), ("L2: + 2 $L_{gm}$", 2, 0, "#f47230", "-"),
          ("L3: + 1 $L_{edge}$", 2, 1, "#00b894", (0, (3, 2)))]
W, H, K, WIDTH = 256, 16, 64, 16
dev = "cuda" if torch.cuda.is_available() else "cpu"


def targets(sig: float) -> torch.Tensor:
    q = (torch.arange(K) + .5) / K
    off = (sig * torch.erfinv(2 * q - 1) * 2 ** .5).to(dev)
    x = torch.arange(W, device=dev).float()
    c = W / 2 + off[:, None]
    return ((x[None] >= c - WIDTH / 2) & (x[None] < c + WIDTH / 2)).float()[:, None].expand(K, H, W).contiguous()


def solve(g: torch.Tensor, wg: float, we: float, steps: int = 2500) -> torch.Tensor:
    m = torch.ones_like(g, dtype=torch.bool)
    e = edge_map(g, m, 0.1, 1)
    p = g[:, 0].mean(0).clone().requires_grad_(True)
    opt = torch.optim.Adam([p], lr=0.02)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 1e-5)
    for _ in range(steps):
        P = p[None, None].expand(K, H, W)
        loss = ssi_loss(P, g, m) + wg * gradient_matching_loss(P, g, m)
        if we:
            loss = loss + we * edge_gradient_loss(P, g, m, e)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    p = p.detach()
    return (p - p[:20].mean()).cpu()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/a_figs")
    ap.add_argument("--steps", type=int, default=2500, help="Adam steps per loss (fewer = quick smoke test)")
    a = ap.parse_args()
    plt.rcParams.update({
        "font.family": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 15,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#c9c9c9", "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True, "savefig.dpi": 200,
        "figure.facecolor": "white"})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True, layout="constrained")
    fig.get_layout_engine().set(wspace=0.06)
    xs = torch.arange(W) - W / 2
    view = (xs >= -40) & (xs <= 40)
    for ax, sig in zip(axes, (2, 8)):
        g = targets(sig)
        ax.fill_between(xs[view], g[:, 0].mean(0).cpu()[view], color="#e6e6e6", lw=0, step="mid",
                        label="GT, averaged over positions")
        for label, wg, we, col, ls in LOSSES:
            p = solve(g, wg, we, a.steps)
            ax.plot(xs[view], p[view], color=col, lw=2, ls=ls, label=label, drawstyle="steps-mid")
            print(f"sigma {sig}: {label:22s} height kept {float(p.max()):.2f}", flush=True)
        note = ("L1 and L2 are identical here", (11, 0.93), "top") if sig == 2 else \
               ("L2 and L3: bump erased", (-38, 0.05), "bottom")
        ax.annotate(note[0], note[1], ha="left", va=note[2], color=INK, fontsize=13)
        ax.set_title(f"Position jitter $\\sigma$ = {sig} px")
        ax.set_xlabel("Pixel, relative to the mean bump position")
        ax.set_xlim(-40, 40)
        ax.grid(axis="x", visible=False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Best prediction (disparity)")
    axes[0].set_ylim(-0.05, 1.15)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside upper center", ncols=4, frameon=False)
    fig.text(0.5, -0.02, f"Simulation, not FLSea data: {WIDTH} px bump, best prediction under each loss "
             "(team repo loss functions)", ha="center", va="top", color=MUTED, fontsize=12)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "toy_edge.png", bbox_inches="tight")
    print("->", out / "toy_edge.png")


if __name__ == "__main__":
    main()

"""B 線報告用圖：從 outputs/B_* 讀取結果，輸出 3 張 PNG 到 outputs/figures/。

用法：python plot_b.py
不需要 GPU，也不會重跑任何實驗。缺少的組別會自動略過。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "outputs/figures"

# 配色（固定順序，不循環）與文字色
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"

plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def load(name):
    """回傳 (summary, 每個 epoch 的 abs_rel)；找不到就回傳 None。"""
    d = os.path.join("outputs", name)
    s_path, v_path = os.path.join(d, "summary.json"), os.path.join(d, "val_log.jsonl")
    if not os.path.exists(s_path):
        print(f"[略過] {name}：找不到 summary.json")
        return None
    s = json.load(open(s_path, encoding="utf-8"))
    v = []
    if os.path.exists(v_path):
        with open(v_path, encoding="utf-8") as f:
            v = [json.loads(l)["abs_rel"] for l in f if l.strip()]
    return s, v


def mean(xs):
    return sum(xs) / len(xs)


def save(fig, fname):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, fname)
    fig.savefig(path)
    plt.close(fig)
    print(f"已存：{path}")


# ---------------------------------------------------------------- 圖 1
def fig_rank():
    """rank 和 val AbsRel：rank 16 飽和。全部 seed 0。"""
    ranks, best, avg = [], [], []
    for r in (4, 8, 16, 32):
        x = load(f"B_lora_r{r}")
        if x is None:
            continue
        s, v = x
        ranks.append(r)
        best.append(s["best_val"]["abs_rel"])
        avg.append(mean(v))
    base = load("B_baseline_392")
    if not ranks or base is None:
        print("[略過] 圖 1：資料不足")
        return
    bs, bv = base

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(ranks, avg, "-o", color=C1, lw=2, ms=8, label="5-epoch mean")
    ax.plot(ranks, best, "-o", color=C2, lw=2, ms=8, label="Best epoch")
    ax.axhline(mean(bv), color=C1, lw=1.2, ls="--")
    ax.axhline(bs["best_val"]["abs_rel"], color=C2, lw=1.2, ls="--")
    ax.text(ranks[0], mean(bv), "Full FT mean", va="bottom", color=TEXT2, fontsize=10)
    ax.text(ranks[0], bs["best_val"]["abs_rel"], "Full FT best", va="bottom",
            color=TEXT2, fontsize=10)

    i16 = ranks.index(16) if 16 in ranks else None
    if i16 is not None:
        ax.annotate(f"r16: {avg[i16]:.4f}", (16, avg[i16]), xytext=(-10, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=10, color=TEXT)

    ax.set_xscale("log", base=2)
    ax.set_xticks(ranks, [str(r) for r in ranks])
    ax.minorticks_off()
    ax.set_xlabel("LoRA rank (q, v, all 12 blocks)")
    ax.set_ylabel("Val AbsRel (lower is better)")
    ax.set_title("LoRA rank saturates at 16")
    ax.legend(loc="upper right")
    ax.text(0, -0.24, "FLSea val, 392 px, 5 epochs, seed 0. Dashed lines: full fine-tuning.",
            transform=ax.transAxes, fontsize=9, color=TEXT2)
    save(fig, "fig1_rank.png")


# ---------------------------------------------------------------- 圖 2
def fig_memory():
    """可訓練參數 vs 顯存：顯存由反向傳播的深度決定。"""
    groups = [  # (實驗名稱, 標籤, 反向傳播深度)
        ("B_baseline_392", "Full FT", "all"),
        ("B_lora_r16", "LoRA r16", "all"),
        ("B_mem_partial4", "Partial (last 4)", "last"),
        ("B_lora_b6_11", "LoRA r8, blocks 6-11", "last"),
        ("B_lora_b8_11", "LoRA r8, blocks 8-11", "last"),
        ("B_mem_decoder_only", "Decoder only", "dec"),
    ]
    style = {
        "all": (C1, "Backprop through all 12 encoder blocks"),
        "last": (C2, "Backprop through last 4-6 blocks"),
        "dec": (C3, "Backprop through decoder only"),
    }
    pts = []
    for name, label, depth in groups:
        x = load(name)
        if x is None:
            continue
        s, _ = x
        pts.append((s["params"]["trainable"] / 1e6, s["perf"]["peak_mem_gb"], label, depth))
    if not pts:
        print("[略過] 圖 2：資料不足")
        return

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    seen = set()
    for p, m, label, depth in pts:
        color, legend = style[depth]
        ax.scatter(p, m, s=90, color=color, edgecolor="white", linewidth=2, zorder=3,
                   label=None if depth in seen else legend)
        seen.add(depth)
    # 標籤位置（點/單位），避免互相重疊
    offset = {
        "Full FT": (-8, 8, "right"), "LoRA r16": (10, 0, "left"),
        "Partial (last 4)": (10, 0, "left"), "LoRA r8, blocks 6-11": (10, 4, "left"),
        "LoRA r8, blocks 8-11": (10, -10, "left"), "Decoder only": (10, 0, "left"),
    }
    for p, m, label, _ in pts:
        dx, dy, ha = offset.get(label, (10, 0, "left"))
        # + 0.0005：四捨五入到 2 位，和表格一致（1.565 → 1.57）
        ax.annotate(f"{label}  {m + 0.0005:.2f} GB", (p, m), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va="center", fontsize=10)

    ax.set_xlim(0, 27)
    ax.set_ylim(0, 6)
    ax.set_xlabel("Trainable parameters (M)")
    ax.set_ylabel("Peak GPU memory (GB)")
    ax.set_title("Memory follows backprop depth, not trainable parameters")
    ax.legend(loc="lower right", fontsize=10)
    ax.text(0, -0.2, "RTX 3080, 392 px, batch 8, bf16. Same GPU for every point.",
            transform=ax.transAxes, fontsize=9, color=TEXT2)
    save(fig, "fig2_memory.png")


# ---------------------------------------------------------------- 圖 3
def fig_curves():
    """逐 epoch 驗證曲線。"""
    runs = [
        ("B_baseline_392", "Full FT", C1, "-"),
        ("B_lora_r16", "LoRA r16", C2, "-"),
        ("B_lora_r32", "LoRA r32 (alpha 64, scale 2)", C3, "-"),
        ("B_lora_r32_a32", "LoRA r32 (alpha 32, scale 1)", C4, "--"),
    ]
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    plotted = 0
    for name, label, color, ls in runs:
        x = load(name)
        if x is None or not x[1]:
            continue
        _, v = x
        ep = list(range(len(v)))
        ax.plot(ep, v, ls, color=color, lw=2, marker="o", ms=6, label=label)
        b = min(range(len(v)), key=v.__getitem__)  # 最佳 epoch 用大一點的點標出
        ax.scatter(b, v[b], s=110, color=color, edgecolor="white", linewidth=2, zorder=4)
        plotted += 1
    if not plotted:
        print("[略過] 圖 3：資料不足")
        plt.close(fig)
        return
    ax.set_xticks(range(5))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Val AbsRel (lower is better)")
    ax.set_title("Validation AbsRel per epoch")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=10)
    ax.text(0, -0.22, "Larger dot = best epoch. Seed 0, 392 px, LoRA lr 1e-4.",
            transform=ax.transAxes, fontsize=9, color=TEXT2)
    save(fig, "fig3_curves.png")


if __name__ == "__main__":
    fig_rank()
    fig_memory()
    fig_curves()

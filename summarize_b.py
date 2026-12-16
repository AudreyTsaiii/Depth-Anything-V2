"""整理 B 線所有實驗，和自己的 B_baseline_392 比較。"""
import csv, glob, json, os

def load(d):
    s = json.load(open(os.path.join(d, "summary.json"), encoding="utf-8"))
    with open(os.path.join(d, "val_log.jsonl"), encoding="utf-8") as f:
        v = [json.loads(l)["abs_rel"] for l in f if l.strip()]
    return s, v

bs, bv = load("outputs/B_baseline_392")
b_best, b_mean = bs["best_val"]["abs_rel"], sum(bv) / len(bv)

rows = []
for d in sorted(p for p in glob.glob("outputs/B_*") if os.path.isdir(p)):
    name = os.path.basename(d)
    if name == "B_lora_smoke" or name.startswith("B_mem_"):
        continue
    if not os.path.exists(os.path.join(d, "summary.json")):
        print(f"[未完成] {name}")
        continue
    s, v = load(d)
    n = min(len(v), len(bv))
    best, mean = s["best_val"]["abs_rel"], sum(v) / len(v)
    rows.append({
        "name": name,
        "trainable": s["params"]["trainable"],
        "best_abs_rel": round(best, 4),
        "best_epoch": s["best_val"]["epoch"],
        "mean_abs_rel": round(mean, 4),
        "d_best": round(best - b_best, 4),       # 負數 = 比 baseline 好
        "d_mean": round(mean - b_mean, 4),
        "better_epochs": f"{sum(v[i] < bv[i] for i in range(n))}/{n}",
        "rmse": round(s["best_val"]["rmse"], 4),
        "d1": round(s["best_val"]["d1"], 4),
        "sec_per_step": s["perf"]["sec_per_step"],
        "peak_mem_gb": s["perf"]["peak_mem_gb"],
    })

cols = list(rows[0])
print("\n" + " | ".join(cols))
for r in rows:
    print(" | ".join(str(r[c]) for c in cols))

with open("outputs/B_results.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
print("\n已存到 outputs\\B_results.csv（可用 Excel 開啟）")
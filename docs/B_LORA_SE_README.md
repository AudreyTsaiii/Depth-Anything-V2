# B：LoRA 與 SE（架構修改與高效微調）

負責人：B　分支：`lora`

在 Depth Anything V2 ViT-S 上加入兩個修改，並在 FLSea（392 輸入）上做消融：

- **LoRA (低秩適應)**：凍結 DINOv2 編碼器，只在每層 attention 的 `qkv` 加上低秩矩陣 `B·A`
- **SE (Squeeze-and-Excitation，通道注意力)**：加在 DPT 解碼器 `scratch.layer1_rn`～`layer4_rn` 之後

兩者都整合在 D 的訓練框架（`training/`）裡，用 config 開關，不需要改其他程式。

---

## 檔案

| 檔案 | 說明 |
|---|---|
| `depth_anything_v2/lora.py` | `LoRAQKV`、`add_lora()`：包住 `qkv`，凍結編碼器 |
| `depth_anything_v2/se.py` | `SE`、`add_se()`：用 forward hook 接在 DPT 的 4 個 `layerN_rn` 之後 |
| `training/model.py` | `build_model()` 依 config 呼叫 `add_lora` / `add_se`；`param_groups()` 為 LoRA、SE 分配學習率 |
| `check_lora.py` | 正確性檢查：初始輸出不變、參數量、梯度只流到 LoRA 和解碼器 |
| `check_se.py` | 正確性檢查：初始輸出不變、SE 參數量與學習率群組、梯度 |
| `summarize_b.py` | 讀取 `outputs/B_*`，和 `B_baseline_392` 比較，輸出 `outputs/B_results.csv` |
| `run_b*.bat` | 實際執行過的實驗指令（Windows） |
| `lora.md` | 設計筆記 |

---

## 使用方式

### LoRA

```
python -m training.train --config configs/train/baseline_vits_392.json --name <名稱> --set lora.enabled=true lora.r=16 lora.alpha=32
```

| 參數 | 預設 | 說明 |
|---|---|---|
| `lora.r` | 8 | rank |
| `lora.alpha` | 16 | 縮放係數為 `alpha / r`；本專題固定 `alpha = 2r` |
| `lora.targets` | `["q","v"]` | 可改為 `["q","k","v"]` |
| `lora.blocks` | `null`（全部 12 層） | 例如 `[8,9,10,11]` 只加在後 4 層 |
| `lora.lr` | 1e-4 | LoRA 參數的學習率 |

- LoRA 會自動凍結編碼器，不能和 `freeze.mode` 同時使用（config 檢查會報錯）
- B 矩陣初始化為 0，所以剛加上時模型輸出和原本完全相同

### SE

```
--set se.enabled=true se.lr=1e-4
```

| 參數 | 預設 | 說明 |
|---|---|---|
| `se.reduction` | 4 | 64 通道 → 16 → 64（原論文用 16，但 64 通道太少） |
| `se.lr` | `null`（同解碼器） | 本專題使用 1e-4 |

- 和原論文不同：使用 `x * (1 + tanh(s))`，最後一層初始化為 0，讓初始輸出完全不變（原論文的 `x * sigmoid(s)` 初始會變成 0.5 倍）
- SE 參數放在 `depth_head.se`，名稱含 `.se`，`param_groups()` 依此分配學習率

### Windows 注意

Anaconda Prompt 不認得單引號，字串和清單要寫成：

```
--set owner=\"B\" lora.targets=[\"q\",\"k\",\"v\"]
```

### 檢查

```
python check_lora.py
python check_se.py
```

預期看到 `max diff 0.0` 和 `grad check ok`。

---

## 結果摘要

設定：`baseline_vits_392.json`、392、5 epochs、bf16、RTX 3080、seed 0（標示者為 2 seeds）。
指標為 FLSea **val** AbsRel（越小越好）；test set 只在最終報告使用。

| 組別 | 可訓練參數 | 最佳 | 5 epoch 平均 | 顯存 |
|---|---|---|---|---|
| 全部微調（2 seeds） | 24.79M（100%） | 0.0801 | 0.0812 | 4.99 GB |
| 部分凍結（最後 4 層）* | 9.83M | — | — | 2.75 GB |
| 只訓練解碼器* | 2.73M | — | — | 1.57 GB |
| LoRA r4 | 2.80M | 0.0890 | 0.0908 | 4.33 GB |
| LoRA r8 | 2.88M | 0.0862 | 0.0866 | 4.33 GB |
| **LoRA r16（2 seeds）** | **3.02M（12.2%）** | **0.0787** | **0.0815** | **4.34 GB** |
| LoRA r32 | 3.32M | 0.0833 | 0.0868 | 4.35 GB |
| LoRA r8 q,k,v | 2.95M | 0.0827 | 0.0843 | 4.39 GB |
| LoRA r8 只加第 8–11 層 | 2.78M | 0.0883 | 0.0909 | 2.51 GB |
| 全部微調＋SE | 24.79M | 0.0810 | 0.0828 | 5.00 GB |
| LoRA r8＋SE | 2.88M | 0.0817 | 0.0844 | 4.35 GB |

\* 只跑 200 步量測顯存，準確度待 E 提供。

**顯存主要由反向傳播的深度決定**：只訓練解碼器（2.73M）1.57 GB，LoRA 12 層（3.02M）4.34 GB；LoRA 第 8–11 層（2.78M）和部分凍結（9.83M）的顯存只差 0.24 GB。
**最佳設定**：LoRA r16、alpha 32、q,v、全部 12 層、lr 1e-4。

**重點**

1. LoRA r16 用 12.2% 的參數，準確度和全部微調相當（2 個 seed 都成立）
2. rank 在 16 飽和，r32 沒有更好
3. 只加在後面幾層可省約一半顯存，但 AbsRel 增加約 0.01
4. SE 在全部微調時沒有幫助，在 LoRA（編碼器凍結）時有改善趨勢
5. 兩個 seed 之間的差異約 0.0024，所以相差 0.005 以內的比較只能視為趨勢

**注意**：不同機器的結果不能直接比較（同設定下，D 的 baseline 是 0.0758，B 的是 0.0791）。比較時請以同一台機器的 baseline 為準。
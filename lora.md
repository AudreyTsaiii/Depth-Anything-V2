# LoRA — 架構改進

分支：`lora`
在 DINOv2 編碼器上加 LoRA，編碼器原權重凍結，只訓練 LoRA 和解碼器。
目前狀態：包裝完成並通過獨立測試；**尚未接進訓練框架**。

---

## 1. 檔案一覽

| 檔案 | 做什麼 | 誰會用到 |
|---|---|---|
| `depth_anything_v2/lora.py` | LoRA 包裝、參數統計、可訓練權重的存檔工具 | D（接進框架）；任何要載入 LoRA 權重的人 |
| `check_lora.py` | 驗證輸出形狀、初始化等價、參數量、梯度流向 | 改了 `lora.py` 後必跑 |
| `overfit_lora.py` | 小資料過擬合測試＋存檔載入來回測試 | B |

`lora.py` 是獨立檔案，沒有被呼叫時不影響其他人的程式。

---

## 2. 設計

| 項目 | 設定 |
|---|---|
| 加在哪裡 | 編碼器每個注意力層的 `qkv` 線性層（q、k、v 合併成一層，輸出順序為 q｜k｜v） |
| 做法 | 原層凍結照常計算，對指定區段加上低秩修正 `B(A(x)) × alpha / r` |
| 預設 | `r=8`、`alpha=16`、只加在 q 和 v、12 層全加 |
| 初始化 | A 隨機、B 為零 → 加上 LoRA 後、訓練前的輸出與原模型完全相同 |
| 凍結範圍 | 編碼器全部凍結；解碼器維持可訓練 |

ViT-S 參數量（實測）：

| 部分 | 參數量 |
|---|---|
| 編碼器（DINOv2 ViT-S） | 22,056,576 |
| 解碼器（DPT） | 2,728,513 |
| 合計（官方模型） | 24,785,089 |

---

## 3. 使用方式

### 建立帶 LoRA 的模型

```python
import torch
from depth_anything_v2.dpt import DepthAnythingV2
from depth_anything_v2.lora import add_lora, count_params, trainable_state_dict

model = DepthAnythingV2(encoder='vits', features=64, out_channels=[48, 96, 192, 384])
model.load_state_dict(torch.load('checkpoints/depth_anything_v2_vits.pth', map_location='cpu'))
model.to(device)

torch.manual_seed(seed)                      # A 是隨機初始化，seed 要在 add_lora 之前設定
add_lora(model, r=8, alpha=16, targets=("q", "v"), blocks=None)
count_params(model)                          # 印出 total / trainable / lora / decoder
```

### `add_lora` 的參數

| 參數 | 預設 | 說明 |
|---|---|---|
| `r` | 8 | rank |
| `alpha` | 16 | 縮放係數，實際倍率為 `alpha / r` |
| `targets` | `("q", "v")` | 加在 q、k、v 的哪幾個，例如 `("q", "k", "v")` |
| `blocks` | `None` | 加在哪幾層；`None` 為全部，或給編號清單如 `[8, 9, 10, 11]` |
| `dropout` | 0.0 | LoRA 分支的 dropout |

### Optimizer 分組

```python
lora_params = [p for k, p in model.named_parameters() if "lora_" in k]
head_params = list(model.depth_head.parameters())
optimizer = torch.optim.AdamW([
    {"params": lora_params, "lr": LORA_LR, "weight_decay": 0.0},
    {"params": head_params, "lr": DECODER_LR},      # 與 baseline 的解碼器學習率相同
])
```

### 存檔與載入

```python
# 存檔：只存 LoRA 和解碼器
torch.save(trainable_state_dict(model), path)

# 載入：先建出同樣結構，再載入
model = DepthAnythingV2(...)
model.load_state_dict(torch.load(official_ckpt, map_location='cpu'))
add_lora(model, r=8, alpha=16)               # r、targets、blocks 必須和訓練時相同
missing, unexpected = model.load_state_dict(torch.load(path), strict=False)
assert not unexpected
```

---

## 4. 接進訓練框架時的約定

1. **順序固定**：建模型 → 載入官方權重 → 設定 seed → `add_lora` → 建 optimizer。
2. **LoRA 參數要有獨立的學習率**，不沿用編碼器的學習率（對 LoRA 太小）。
3. **凍結的參數不要放進 optimizer**；用 `p.requires_grad` 或名稱含 `lora_` 篩選。
4. **編碼器外面不能包 `torch.no_grad()` 或 `detach`**，否則程式不報錯，但 LoRA 不會更新。
5. **評估或推論時，載入微調權重前必須先呼叫 `add_lora`**，且設定與訓練時相同。
6. **權重的 key 會改變**：包裝後原本的 `pretrained.blocks.N.attn.qkv.weight` 變成 `pretrained.blocks.N.attn.qkv.base.weight`，所以官方權重要在 `add_lora` 之前載入。
7. **不要對同一個模型呼叫兩次 `add_lora`**（程式會擋下）。
8. LoRA 開關關閉時，行為應與 baseline 完全相同。

建議的 config 欄位：`lora.enabled`、`lora.r`、`lora.alpha`、`lora.targets`、`lora.blocks`、`lora.lr`。

---

## 5. 驗證結果

測試環境：Windows 11、RTX 2080 Ti（11GB）、Python 3.10、PyTorch GPU 版（cu126）。

### 參數量與初始化（`check_lora.py`，輸入 2×3×392×392）

| 設定 | 總參數 | 可訓練 | LoRA | LoRA 佔編碼器 | 輸出形狀 | 與原模型最大差異 | 梯度檢查 |
|---|---|---|---|---|---|---|---|
| r=4 | 24,858,817 | 2,802,241 | 73,728 | 0.33% | (2, 392, 392) | 0.0 | 通過 |
| r=8 | 24,932,545 | 2,875,969 | 147,456 | 0.67% | (2, 392, 392) | 0.0 | 通過 |
| r=16 | 25,080,001 | 3,023,425 | 294,912 | 1.34% | (2, 392, 392) | 0.0 | 通過 |

- LoRA 參數量 = 12 層 × 2 個目標 × 2 × 384 × r = 18,432 × r，實測與公式一致。
- 最大差異為 0.0：加上 LoRA 後的初始輸出與官方模型相同。
- 梯度檢查：梯度只流到 LoRA 和解碼器，編碼器原權重沒有梯度。

可訓練參數的對照基準：

| 做法 | 可訓練參數 |
|---|---|
| 只訓練解碼器 | 2,728,513 |
| LoRA r=8 ＋ 解碼器 | 2,875,969 |
| 全部微調 | 24,785,089 |

### 小資料過擬合（`overfit_lora.py`）

設定：4 張範例圖、392×392、r=8、L1 loss、AdamW、300 步；LoRA 學習率 1e-3、解碼器 1e-4。
目標是人造的漸層圖，**只用來驗證流程，數字沒有物理意義**。

| 模式 | 起始 loss | 300 步後 | 可訓練參數 | 顯存峰值 | 存檔載入來回差異 |
|---|---|---|---|---|---|
| LoRA ＋ 解碼器 | 1.2688 | 0.0231 | 2,875,969 | 1,975 MB | 0.0 |
| 只有 LoRA（解碼器凍結） | 1.2688 | 0.0137 | 147,456 | 1,954 MB | 0.0 |

- 解碼器凍結時 loss 仍下降，確認梯度有流進 LoRA。
- 兩種模式起始 loss 相同，seed 固定後結果可重現。
- 存檔載入後輸出一致，只存可訓練權重的做法可行。
- 兩種模式的顯存幾乎相同：LoRA 減少的是可訓練參數，不是顯存，因為反向傳播仍經過整個編碼器。
- 此測試的學習率和 loss 都不是正式設定，不能用來比較哪種模式較好。

---

## 6. 重現驗證

所有指令在 repo 根目錄執行，權重放在 `checkpoints/depth_anything_v2_vits.pth`。

```
python check_lora.py
python overfit_lora.py
```

`check_lora.py` 預期輸出（r=8）：

```
device cuda
shape (2, 392, 392)
max diff 0.0
total 24,932,545 | trainable 2,875,969 | lora 147,456 | decoder 2,728,513
grad check ok
```

- 測其他 rank：修改 `check_lora.py` 中 `add_lora(model, r=8, ...)` 的 `r`。
- 測只訓練 LoRA：把 `overfit_lora.py` 開頭的 `LORA_ONLY` 改成 `True`。
- 執行時出現 `xFormers not available` 是正常訊息。
- `overfit_lora.py` 會產生暫存檔 `lora_test.pth`，不要 commit。

---

## 7. 已知事項

- 訓練第一步時，LoRA 的 A 矩陣梯度為零（因為 B 初始為零），第二步起才有梯度，屬正常現象。
- 輸入邊長必須是 14 的倍數（392、518 皆可）。
- 目前只支援注意力層的 `qkv`；注意力輸出的 `proj` 和 MLP 層尚未支援。
- 尚未用專案的真實資料集和 loss 測試。

---

## 8. 待辦

- [ ] 接進 D 的訓練框架
- [ ] 用真實資料集與正式 loss 重做小資料測試
- [ ] 與 D 確認 LoRA 學習率（第 4 天）
- [ ] 在桌機重跑 392 baseline，與 D 的分數對照
- [ ] rank（4、8、16）與插入位置實驗（第 5–8 天）
- [ ] 與 E 的三種凍結做法合併成同一張比較表（第 8 天）
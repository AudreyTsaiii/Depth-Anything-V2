# Loss 線（組員 A）— Ablation 1

純 PyTorch，不依賴 D 的訓練框架或 C 的 dataloader：D 只要 `build_loss(...)` 後在 training step 裡呼叫一次。
所有約定都和 `evaluation/` 一致：預測是 DA V2 的原始輸出（相對逆深度 / disparity），GT 是公尺深度，
loss 在 disparity 空間逐張影像計算。

| 檔案 | 用途 | 執行 |
|---|---|---|
| `losses/depth_losses.py` | `DepthLoss`、`build_loss`、ablation presets | 被訓練程式 import |
| `losses/sanity_check.py` | 隨機 tensor 單元測試（19 項，PASS/FAIL） | `python -m losses.sanity_check` |
| `losses/overfit_loss.py` | GPU 小資料煙霧測試：各 preset 訓練 ViT-S，392，ViT-B 偽標籤 | `python -m losses.overfit_loss --steps 150` |
| `losses/calibrate_edge.py` | 在真實 FLSea 訓練集上選 `edge_tau` | 見下方「τ 校準」 |
| `analysis/edge_metrics.py` | 邊緣帶 / 平坦區 AbsRel、DBE 邊界誤差（讀和 `evaluation.evaluate` 相同的 `pred/*.npy`） | 見下方「評估」 |
| `analysis/a_figs.py` | 簡報第 17–20 頁的表格和圖（消融表、邊緣誤差佔比、權重敏感度、定性放大圖） | 見第 8 節 |
| `analysis/a_diag.py` | 診斷：預測在 GT 邊界上的陡峭度、GT 邊界和影像輪廓是否對齊 | 見第 8 節 |
| `analysis/toy_edge.py` | 模擬：位置不確定的小結構在各 loss 下的最佳預測（不需資料） | `python analysis/toy_edge.py` |
| `docs/a_loss/` | FLSea 正式結果：`results.csv/md`、`experiments.csv`、`figs/` | — |

## 1. 公式

對每張影像，在有效像素集合 M 上（GT 轉成 disparity `g = 1/depth`）：

- **對齊**（`align="median"`，MiDaS / DA V1 做法）：
  `p̂ = (p − median(p)) / mean|p − median(p)|`，`ĝ` 同理。
  `align="lstsq"`：最小平方解 s, t，使 `s·p + t ≈ g`，再拿 `p̂ = s·p + t`、`ĝ = g`。
- **L_ssi** = mean_M |p̂ − ĝ|。`trim>0` 時每張影像丟掉殘差最大的 trim 比例（DAv2 對偽標籤用 0.1）。
- **L_gm**（MiDaS，4 個尺度 k=0..3，步長 2^k）：令 R = p̂ − ĝ，
  `L_gm = Σ_k Σ (|∂x R_k| + |∂y R_k|) / |M_k|`，只算兩端都有效的像素對。
- **L_edge**（我們加的）：同一個殘差梯度，但用邊緣圖 E 加權、除以邊緣權重總和：
  `L_edge = Σ_k Σ w·(|∂x R_k| + |∂y R_k|) / Σ w`，`w = max(E_i, E_{i+1})`，粗尺度的 E 用 max-pool 下採樣（細邊緣不會消失）。
  - `edge_source="gt"`：E = 1 若 `|∇ ĝ| ≥ edge_tau`（ĝ 是 median/MAD 正規化後的 GT disparity，所以一個 τ 適用於所有影像），再膨脹 `edge_dilate` px。E 不回傳梯度。
  - `edge_source="image"`（對照組）：E = 輸入影像灰階經 Gaussian blur 後 Sobel 強度最大的 `edge_image_frac`（預設 10%）像素。影像邊緣包含紋理、懸浮粒子、光斑；深度邊緣不包含。
- **總和**：`L = w_ssi·L_ssi + w_gm·L_gm + w_edge·L_edge`。`w_edge=0` 時和 MiDaS / DAv2 的 loss 完全相同（sanity check 第 7 項驗證到 1e-7）。

**為什麼要 L_edge？** L_gm 除以全部有效像素數，水下場景大部分是平滑海床，岩石輪廓、珊瑚台邊緣只佔幾 %，
它們的梯度誤差在 L_gm 裡被稀釋。L_edge 只在深度邊緣上取平均，邊緣像素佔比多少都不影響它的量級。
DAv2 論文 B.7 也觀察到加大 gradient matching 權重會讓預測更銳利；L_edge 是把這個權重集中在真正的深度不連續處，
而不是全圖一起加大（後者會連平坦區的雜訊一起拉）。

## 2. API 與 D 的整合方式

```python
from losses import build_loss

crit = build_loss(cfg["loss"])          # 例：{"preset": "ssi_gm_edge", "w_edge": 1.0, "edge_tau": 0.5}
# 或 build_loss("ssi_gm", w_gm=4.0)

for img, depth_m, mask in loader:       # img (B,3,H,W) 已正規化；depth_m (B,H,W) 公尺；mask (B,H,W) bool，可為 None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = model(img)               # (B,H,W) 原始 disparity 輸出
    loss, logs = crit(pred, depth_m, mask, gt_type="depth", image=img)   # image 只有 edge_source="image" 會用
    loss.backward()
    # logs = {"loss","ssi","gm","edge","edge_frac","valid_frac"}，都是 float，直接寫進 log
```

- `pred` 可為 `(B,H,W)` 或 `(B,1,H,W)`，任何 dtype（內部轉 float32）。解析度和 GT 不同時會 bilinear 放大到 GT 大小。
- GT 的無效像素可以是 0 / NaN / inf：不會進入運算，也不會產生 NaN 梯度。`mask=None` 時用 `isfinite & gt>0`。
  建議 C 的 loader 直接給 `evaluation.metrics.valid_mask(gt, min_depth, max_depth)`，訓練和評估用同一個 mask。
- 偽標籤（teacher disparity）當 target：`gt_type="disparity"`，並照 DAv2 設 `trim=0.1`。
- 有效像素少於 `min_valid`（預設 64）的影像整張不計。全部無效時 loss = 0，梯度有限。

| 參數 | 預設 | 說明 |
|---|---|---|
| `w_ssi` / `w_gm` / `w_edge` | 1 / 2 / 0 | 三項權重（預設 = DAv2 論文 1:2） |
| `align` | `"median"` | `"median"`（MiDaS）或 `"lstsq"` |
| `gm_scales` | 4 | L_gm 與 L_edge 的尺度數 |
| `trim` | 0 | 每張影像丟掉的最大殘差比例 |
| `edge_source` | `"gt"` | `"gt"` 或 `"image"` |
| `edge_tau` | 0.5 | GT 邊緣閾值（正規化 disparity 單位）；**要在 FLSea 上校準**，392 的校準值是 **0.1**（正式實驗都用 0.1） |
| `edge_dilate` | 1 | 邊緣帶半寬（px，訓練解析度） |
| `edge_image_frac` | 0.1 | `edge_source="image"` 時取最強的比例 |

## 3. 消融計畫（392 解析度，其餘設定由 D 在 day 4 鎖定）

公平比較：同 split、同初始權重（DA V2-S）、同步數、同 effective batch、同 seed、同評估流程；只改 loss。
以 val AbsRel 選 checkpoint，test 只在最後報一次。

**主表（Ablation 1）**

| ID | preset | 內容 | 回答的問題 |
|---|---|---|---|
| L1 | `ssi` | 只有 L_ssi | gradient matching 在水下資料有沒有用 |
| L2 | `ssi_gm` | L_ssi + 2·L_gm（論文設定，全組 baseline） | — |
| L3 | `ssi_gm_edge` | L2 + 1·L_edge（GT 深度邊緣） | 我們的修改 |
| L3b | `ssi_gm_iedge` | L2 + 1·L_edge（影像邊緣） | 邊緣要從深度來還是從影像來就夠 |

**權重敏感度**（day 7–8，優先順序由上到下，時間不夠就砍下面的）

| 掃描 | 值 | 固定 |
|---|---|---|
| w_edge | 0.5, **1**, 2, 4 | w_gm = 2 |
| w_gm | 1, **2**, 4 | w_edge = 0（看「全圖加大 GM」和「只在邊緣加」的差別） |
| edge_tau | 校準值 ×0.5、×2 | 最佳 w_edge |

粗體是主表已經跑過的點，不用重跑。最佳設定在 day 9 用第二個 seed 重跑一次，報兩個 seed 的平均與差距。

**每個 run 要報的數字**：`evaluation.evaluate` 的 AbsRel / RMSE / δ1（整體 + per-sequence），
加上 `analysis.edge_metrics` 的 `abs_rel_edge`、`abs_rel_flat`、`dbe_acc`、`dbe_comp`。
預期 L_edge 對整體 AbsRel 影響很小（邊緣只佔幾 % 像素），差異應該出現在邊緣帶與 DBE；
如果整體 AbsRel 變差，要看是平坦區變差（權重太大，拉壞海床）還是邊緣帶本身沒改善。

## 4. τ 校準（FLSea 下載、C 的 split 完成後做一次）

```powershell
.venv\Scripts\python -m losses.calibrate_edge --list splits/train.txt --data-root D:/data/FLSea --size 392 --n 300
```

會印出各 τ 下邊緣帶佔有效像素的比例（平均、中位數、p10、p90、無邊緣的影像數）和 per-sequence 結果。
選讓邊緣帶落在約 **5–10%** 的 τ：太多就變成第二個 L_gm，太少就只靠少數像素。
邊緣是在訓練解析度上算的，像素差會隨解析度變小，所以 518 的整合實驗要用 `--size 518` 再跑一次確認。
FLSea 的遠處背景來自 photogrammetry、品質不好；若某些序列遠景造成大量假邊緣，要回報 C 一起決定 `max_depth`。

## 5. 評估：邊緣帶 / 平坦區 / DBE

```powershell
.venv\Scripts\python -m analysis.edge_metrics --self-test
.venv\Scripts\python -m analysis.edge_metrics --list splits/test.txt --data-root D:/data/FLSea --pred-dir outputs/<run>/pred --out outputs/<run>/edge
```

- 讀取、mask、lsq_disp 對齊都直接呼叫 `evaluation/` 的函式，所以 `abs_rel` 欄位應該和 `evaluation.evaluate` 一致。
- `abs_rel_edge`：GT 深度邊緣帶（`--tau`，膨脹 `--dilate`=2 px，GT 解析度）上的 AbsRel；`abs_rel_flat`：其餘有效像素。
- `dbe_acc`：預測邊界到最近 GT 邊界的平均距離（px）；`dbe_comp`：GT 邊界到最近預測邊界的平均距離。截斷在 `--dbe-max`=10 px（iBims-1 的 DBE 定義）。
  邊界用 Canny 在正規化 disparity 上取，GT 和預測用同一組參數，並忽略有效區域的邊緣（GT 破洞不算深度邊緣）。
- 輸出 `edge_metrics.json`（整體 + per-sequence）與 `edge_per_image.csv`。

## 6. 程式驗證（12/11，正式結果見第 8 節）

**`python -m losses.sanity_check`：19/19 PASS。** 重點：
仿射變換後的 GT 當預測 → loss ≈ 0（median 3e-5、lstsq 1e-7）；無效像素塞 NaN / inf / 1e4 → loss 與梯度完全不變；
全部無效 → loss 0、梯度有限；depth 與 1/depth（disparity）輸入結果相同；w_edge=0 與論文 loss 相同；
對「模糊的深度階梯」L_edge/L_gm 比值是「全圖均勻雜訊」的 4.8 倍（只對邊緣誤差敏感）；
平滑斜坡不產生邊緣、mask 邊界不算邊緣；trim 0.1 讓 5% 離群標籤的影響減半；bf16、(B,1,H,W)、低解析度預測都能用。

**`python -m analysis.edge_metrics --self-test`：3/3 PASS。** GT 當預測 → 全部 0；模糊預測 → 邊緣帶 AbsRel 0.362 vs 平坦區 0.022（整體只有 0.044，邊緣誤差被整體平均掩蓋）；
物體平移 3 px → DBE ≈ 2.6 px。

**`python -m losses.overfit_loss --steps 150`**（RTX 5060 Laptop，ViT-S 學 ViT-B 偽標籤，20 張官方範例圖，392，bs 4，lr 5e-6 / 5e-5）：

| preset | AbsRel 整體 | AbsRel 邊緣帶 | AbsRel 平坦區 | DBE comp (px) | loss 計算 ms/step |
|---|---|---|---|---|---|
| 起點（ViT-S zero-shot） | 0.1192 | 0.1817 | 0.1099 | 2.65 | — |
| ssi | 0.0719 | 0.1600 | 0.0589 | 2.80 | 5.0 |
| ssi_gm | 0.0531 | 0.0948 | 0.0471 | 1.40 | 3.5 |
| ssi_gm_edge | 0.0483 | 0.0778 | 0.0435 | 1.28 | 5.6 |
| ssi_gm_iedge | 0.0514 | 0.0893 | 0.0452 | 1.92 | 9.6 |

這只證明管線能跑、每一項 loss 都在下降、開銷很小（loss 計算每步只有幾 ms，第一個 preset 含 GPU 暖機；峰值顯存 2.3–2.5 GB 各組相同）。
同一個指令重跑一次（cudnn / bf16 非決定性）：ssi_gm 0.0525 / 邊緣帶 0.0923 / DBE 1.74，ssi_gm_edge 0.0479 / 0.0807 / 1.35，
也就是整體 AbsRel 差約 0.001、邊緣帶差約 0.003、DBE 差到 0.3 px。加上同一組圖訓練又評估、陸上影像、只有 150 步，**不能當作 FLSea 上的結論**。
方向和預期一致，兩次都成立：只有 L_ssi 時邊緣帶幾乎沒改善（0.18→0.16），加上 L_gm 才改善；L_edge 再把邊緣帶誤差壓低約 0.01–0.02。

## 7. 當時的待確認事項（12/11）

- FLSea GT 的無效值編碼（0？NaN？）與遠景品質：拿到資料後用 `evaluation.sanity_check` 和 `calibrate_edge` 看一次。
- D 的 loader 是否輸出 `(img, depth_m, mask)`；若 GT 和影像解析度不同，loss 會把預測放大到 GT 大小，邊緣在 GT 解析度上算。
- 讀含中文路徑的檔案：`evaluation/datasets.read_rgb_bgr` 用 `cv2.imread`，Windows 上路徑有非 ASCII 字元會讀不到；資料放在 `D:/data/FLSea` 這種純英文路徑就沒問題。

## 8. FLSea 正式結果（12/18）

完整討論在 GitHub Issue「[A→D, E] Loss 消融完成」。數字和圖都放在 `docs/a_loss/`。

### 設定

- 共同設定：`configs/train/baseline_vits_392.json`，也就是 ViT-S、392、全部微調、encoder lr 2e-6、decoder 10×、poly、bf16、batch 8、5 epochs。各組**只改 `loss`**
- 全部在同一台 RTX 3090 Ti 上跑，程式版本 `22306902`
- 每個 run 用 val AbsRel 選 best checkpoint。所有數字都是 FLSea **val**（tiny_canyon），**test 沒有用來比較或選模型**
- 邊緣指標用 `analysis.edge_metrics`：
  - `--tau 0.03`、膨脹 2 px，邊緣帶約佔有效像素 5.9%
  - DBE 上限 10 px
  - 對齊方式 lsq_disp

### 主表（val，平均 ± 標準差）

| Loss | seeds | AbsRel | RMSE (m) | δ1 | 邊緣帶 AbsRel | 平坦區 AbsRel | DBE acc (px) | DBE comp (px) |
|---|---|---|---|---|---|---|---|---|
| 零樣本 | — | 0.1066 | 0.3737 | 0.8995 | 0.1579 | 0.1039 | 6.87 | 8.44 |
| L1：L_ssi | 3 | 0.0769 ± 0.0006 | 0.2442 ± 0.0071 | 0.9373 ± 0.0022 | 0.1106 ± 0.0015 | 0.0750 ± 0.0006 | 6.02 ± 0.07 | 7.56 ± 0.06 |
| L2：+ 2 L_gm（論文，baseline） | 3 | 0.0791 ± 0.0030 | 0.2271 ± 0.0079 | 0.9369 ± 0.0077 | 0.1160 ± 0.0014 | 0.0770 ± 0.0031 | 9.02 ± 0.54 | 9.77 ± 0.10 |
| L3：L2 + 1 L_edge（GT 邊緣） | 3 | 0.0795 ± 0.0013 | 0.2332 ± 0.0025 | 0.9355 ± 0.0049 | 0.1118 ± 0.0035 | 0.0777 ± 0.0012 | 8.09 ± 0.75 | 9.51 ± 0.28 |
| L3b：L2 + 1 L_edge（影像邊緣） | 1 | 0.0868 | 0.2403 | 0.9245 | 0.1279 | 0.0846 | 9.65 | 9.89 |

權重敏感度（seed 0）：

| | 0 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|
| w_gm（w_edge = 0）的 AbsRel / DBE comp | 0.0776 / 7.51 | — | 0.0774 / 9.55 | 0.0758 / 9.65 | 0.0878 / 9.89 |
| w_edge（w_gm = 2）的 AbsRel / DBE comp | 0.0758 / 9.65 | 0.0804 / 9.86 | 0.0802 / 9.82 | 0.0809 / 9.72 | — |

### 結論

3 個 seed 的 Welch t 檢定，沒有做多重比較校正，p 值僅供參考。

- **整體 AbsRel**：L1、L2、L3 的差距都在雜訊內
- **L_gm 是取捨**（L1 → L2）：
  - RMSE −7%（p = 0.05）
  - 但邊界明顯變差：邊緣帶 AbsRel +4.9%、DBE acc 6.0 → 9.0 px（p = 0.01）、DBE comp 7.6 → 9.8 px（p < 0.001）
  - 只要 w_gm > 0，DBE comp 就接近上限
- **L_edge（L2 → L3）**：
  - 邊緣帶 AbsRel 0.1160 → 0.1118，但不顯著（p = 0.16）
  - w_edge 在 0.5–2 之間沒有一致的趨勢
- **影像邊緣（L3b）明顯變差**
- **整合版維持 `ssi_gm`（論文 1 : 2），不加 L_edge**
- **原因（`a_diag.py`、`toy_edge.py`）**：
  - L2、L3 在 GT 邊界上的陡峭度只有 L1 的一半
  - GT 邊界和影像輪廓是對齊的，所以不是標註偏移造成的
  - 模擬顯示，當小結構的位置不確定時，L_gm 的最佳解是把它抹平；L_edge 用同一個梯度殘差，所以救不回來
  - 這和第 1 節引用的論文觀察（加大 L_gm 讓預測更銳利）相反

### 重現（Windows cmd，在 repo 根目錄）

各組的 `--set`（L1、L2、L3 另外跑 `seed=1`、`seed=2`，名稱加 `_s1`、`_s2`）：

| 名稱 | loss 設定 |
|---|---|
| `A_L1_ssi` | `loss.preset=ssi` |
| `A_L2_ssi_gm` | `loss.preset=ssi_gm` |
| `A_L3_edge` | `loss.preset=ssi_gm_edge loss.edge_tau=0.1` |
| `A_L3b_iedge` | `loss.preset=ssi_gm_iedge loss.edge_image_frac=0.02` |
| `A_we05` / `A_we2` | `loss.preset=ssi_gm_edge loss.edge_tau=0.1 loss.w_edge=0.5`（或 `2`） |
| `A_wgm1` / `A_wgm4` | `loss.preset=ssi_gm loss.w_gm=1`（或 `4`） |

```bat
set CFG=configs/train/baseline_vits_392.json
set ROOT=<FLSea 資料根目錄>
:: 1. 訓練
python -m training.train --config %CFG% --name A_L3_edge --set data.root=%ROOT% owner=A loss.preset=ssi_gm_edge loss.edge_tau=0.1
:: 2. 用 best checkpoint 存 val 預測（零樣本 A_zeroshot 不加 --ckpt）
python -m training.train --config %CFG% --name A_L3_edge --set data.root=%ROOT% owner=A loss.preset=ssi_gm_edge loss.edge_tau=0.1 --eval-only --ckpt outputs/A_L3_edge/ckpt/best.pth --split val --save-pred --tag eval_val
:: 3. 邊緣指標
python -m analysis.edge_metrics --list splits/val.txt --data-root %ROOT% --pred-dir outputs/A_L3_edge/eval_val/pred --out outputs/A_L3_edge/edge_val --tau 0.03
:: 4. 定性圖用的預測（E 的 6 張固定樣本，只用來畫圖；只需要零樣本、L1、L2、L3 的 seed 0）
python -m training.train --config %CFG% --name A_L3_edge --set data.root=%ROOT% data.test_list=evaluation/qual_samples.txt owner=A --eval-only --ckpt outputs/A_L3_edge/ckpt/best.pth --split test --save-pred --tag eval_qual
:: 5. 表格和圖，輸出到 outputs/a_figs/
python analysis/a_figs.py --root %ROOT%
python analysis/a_diag.py --root %ROOT%
python analysis/toy_edge.py
```

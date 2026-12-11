# FLSea 資料交接

本文件對接 [evaluation/README.md](../evaluation/README.md) 的 GT、深度範圍、split 與資料版本需求。

## GT 單位與深度範圍

| 項目 | 設定／檢查結果 |
|---|---|
| GT 格式 | float32 TIFF，608 × 968 |
| 單位 | 公尺，`scale_to_m = 1.0` |
| 無效像素 | 0；讀取時另遮罩 NaN／Inf |
| 有效 GT 範圍 | 約 0.273098～38.897907 m |
| 建議評估範圍 | `min_depth = 0.001`、`max_depth = 40.0` |
| 程式現況 | 評估工具仍使用暫定的 20 m，尚未修改 |

完整統計涵蓋 20,485 個可用樣本：20 m 上限會排除約 **0.0678%** 的有效 GT 像素，40 m 則涵蓋目前全部有效深度。40 m 是本專題的建議評估上限，並非官方指定值。

範圍定稿後，loader、訓練 config 與評估工具應使用一致遮罩：

```python
valid = np.isfinite(gt_m) & (gt_m > 0.001) & (gt_m < 40.0)
```

超出範圍的 GT 排除計分。任務維持相對深度：模型輸出相對逆深度，以 `lsq_disp` 對齊評估；主結果採 `per_image`，以 val AbsRel 選 checkpoint。

## 正式 split

原始 RGB／GT 共 **20,493 對**；排除 8 張無有效 GT 的影像後，可用 **20,485 對**。正式 `splits/train.txt`、`splits/val.txt`、`splits/test.txt` **尚未提交**。

依已同意的序列／場景分組原則，完成重疊檢查後交付，避免重疊場景跨集合。清單配合評估工具，每行為空白分隔的 RGB 與 GT 相對路徑：

```text
canyons/flatiron/imgs/<timestamp>.tiff canyons/flatiron/depth/<timestamp>_SeaErra_abs_depth.tif
```

交付時附各集合數量、序列／場景分組、排除清單與 split 檔案的 SHA-256。

## 資料版本與完整性

- 固定使用 [FLSea VI](https://www.kaggle.com/datasets/viseaonlab/flsea-vi) 的 **Kaggle version 5**。
- 使用 12 個序列的原始 RGB（`imgs/`）與相同時間戳 GT；不含 Stereo 或增強版 RGB。
- 已完成所選 40,998 個檔案的 CRC 校驗並記錄逐檔 SHA-256。
- [下載與校驗說明](FLSEA_DATA_DOWNLOAD.md)、[來源版本紀錄](../data_manifests/flsea_vi_v5/source.json)、[逐檔 SHA-256](../data_manifests/flsea_vi_v5/SHA256SUMS) 與 [8 張排除清單](../data_manifests/flsea_vi_v5/excluded_samples.json) 已提供，供核對資料內容。
- 大型影像不提交至 Git；以固定來源版本、檔案校驗清單與正式 split 確保實驗使用相同資料。

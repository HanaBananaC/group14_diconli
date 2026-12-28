# TF-IDF + LR vs Transformer（dev，雙向推論）

兩邊都用官方 evaluation_functions 在同一份 dev 上評分。LR 沒有隨機性，只有一組結果；Transformer 為 seed 42／43／44 的平均 ± 標準差。差距 = Transformer − LR，單位為百分點。

注意：Transformer 每個 run 都在 dev 上挑最佳 epoch（`dico_train.py` 的 `--select_by`），所以它的 dev 分數會略為偏高；LR 的 C 只用訓練集交叉驗證挑選，沒有用到 dev。這個差異遠小於兩者 15～33 點的差距，不影響結論。

## 1. 官方分數

| Track | Transformer | LR WF1 | Transformer WF1 | 差距 | LR SoftCons | Transformer SoftCons | 差距 | LR HardCons | Transformer HardCons | 差距 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 英文 | deberta-v3-base | 0.500 | 0.829 ± 0.016 | +32.9 | 0.924 | 0.937 ± 0.019 | +1.3 | 0.570 | 0.871 ± 0.025 | +30.1 |
| 2 西語 | mdeberta-v3-base | 0.511 | 0.772 ± 0.013 | +26.1 | 0.928 | 0.923 ± 0.020 | -0.5 | 0.585 | 0.830 ± 0.013 | +24.5 |
| 3 巴斯克語 | mdeberta-v3-base | 0.538 | 0.733 ± 0.016 | +19.5 | 0.953 | 0.907 ± 0.011 | -4.6 | 0.643 | 0.794 ± 0.016 | +15.2 |
| 4 跨語言 | mdeberta-v3-base | 0.514 | 0.747 ± 0.008 | +23.3 | 0.942 | 0.886 ± 0.015 | -5.5 | 0.596 | 0.787 ± 0.015 | +19.1 |

## 2. 和 Transformer 每個 seed 比較

LR 是否連 Transformer 最差的 seed 都比不上。

| Track | LR WF1 | Transformer WF1（3 seed 範圍） | LR HardCons | Transformer HardCons（3 seed 範圍） |
|---|---|---|---|---|
| 1 英文 | 0.500 | 0.818～0.847 | 0.570 | 0.852～0.899 |
| 2 西語 | 0.511 | 0.761～0.787 | 0.585 | 0.823～0.845 |
| 3 巴斯克語 | 0.538 | 0.721～0.752 | 0.643 | 0.783～0.812 |
| 4 跨語言 | 0.514 | 0.739～0.754 | 0.596 | 0.774～0.803 |

## 3. 錯誤數量

格式為「LR vs Transformer 3 seed 平均（最少～最多）」。可逆配對指有反向對應的片語對，SoftCons 與 HardCons 只看這些配對。

| Track | dev 筆數 / 可逆配對 | 單筆答錯 | 兩方向不一致的配對（SoftCons） | 未兩方向都答對的配對（HardCons） |
|---|---|---|---|---|
| 1 英文 | 660 / 277 | 323 vs 113（99～121） | 21 vs 17（13～23） | 119 vs 36（28～41） |
| 2 西語 | 660 / 277 | 314 vs 148（142～152） | 20 vs 21（15～25） | 115 vs 47（43～49） |
| 3 巴斯克語 | 660 / 277 | 291 vs 174（162～181） | 13 vs 26（23～29） | 99 vs 57（52～60） |
| 4 跨語言 | 3960 / 1662 | 1864 vs 1013（974～1055） | 97 vs 189（162～210） | 671 vs 354（327～376） |

## 4. Track 4 依語言組合

Transformer 數值取自簡報，為 3 個 seed 的集成預測（不是平均），僅供參考。

| 語言組合 | LR WF1 | Transformer WF1 | 差距 | LR HardCons | Transformer HardCons | 差距 |
|---|---|---|---|---|---|---|
| en ↔ es | 0.505 | 0.763 | +25.8 | 0.579 | 0.801 | +22.2 |
| en ↔ eu | 0.522 | 0.739 | +21.7 | 0.608 | 0.778 | +17.0 |
| es ↔ eu | 0.515 | 0.731 | +21.6 | 0.601 | 0.774 | +17.3 |

## 重點

- Transformer 在 WF1 領先 19.5～32.9 點、HardCons 領先 15.2～30.1 點，英文差距最大、巴斯克語最小。
- 四個 Track 的 LR 在 WF1 與 HardCons 上都低於 Transformer 表現最差的 seed，差距不是 seed 變異造成的。
- LR 的 SoftCons 在 Track 2、3、4 反而較高，但未兩方向都答對的配對數仍明顯較多（第 3 節）：SoftCons 只看兩個方向的預測是否相容、不管對錯，比較模型應以 WF1 與 HardCons 為主。

資料來源：Transformer 數值取自組員李哲瑋提供的 `transformer_track_summary.csv` 與 `transformer_seed_audit.csv`（每個 seed 都通過官方分數與混淆矩陣核對）；Track 4 語言組合取自小組簡報。

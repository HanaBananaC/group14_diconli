# DiCo-NLI 傳統 Baseline：TF–IDF + Logistic Regression

SemEval-2027 Task 2（DiCo-NLI）· Group 14 · 彭逸廷 B1328015
分工：文獻研究與傳統模型（Checkpoint 3 程式碼）

這個資料夾是本組的傳統模型 baseline，四個 Track 都可以在 CPU 上約 1 分鐘內跑完。分數由官方
`evaluation_functions` 計算，因此可以和組員的深度學習模型直接比較。

## 繳交內容對照

Checkpoint 3 分工：實作四個 Track 的 Baseline、產出逐筆 Dev 預測（3-0）；整理基準模型的實驗設定、比較傳統模型與 Transformer（3-1）。
交件時向彭逸廷收取的是 Baseline 程式、設定與四軌預測；同一 Dev 集的正式分數比較表由張棠棠評分後提供。

| 項目 | 檔案 |
|---|---|
| Baseline 程式 | `src/` |
| 實驗設定（每個 Track 一列） | `results/baseline_settings.csv` |
| 四個 Track 的逐筆預測（官方提交格式） | `results/track{1..4}/dev_predictions.csv`；另附給張棠棠的 `baseline_dev_predictions.zip`（檔名同李哲瑋的 `track{N}_predictions.csv`） |
| 逐筆明細（原文、真實與預測標籤、機率、共同詞比例） | `results/track{1..4}/dev_details.csv` |
| 官方 scorer 原始輸出 | `results/track{1..4}/official_scorer/scores.json`、`scores.txt` |
| 四個 Track 分數彙整 | `results/summary.csv` |
| 和 Transformer 比較（初步，供張棠棠核對） | `results/comparison_vs_transformer.md`（`.csv`） |
| Track 1 特徵消融 | `results/ablation_track1.csv` |

## 資料夾內容

```
src/
  dico_baseline.py            主程式：訓練、雙向推論、輸出預測與官方分數
  compare_with_transformer.py 分數層級比較：LR vs 組員的 Transformer
  compare_models.py           逐筆比較：讀入兩個以上系統的 dev 預測，輸出比較報告
  common.py                   標籤編碼、資料讀取、共同詞比例
  scoring.py                  官方 scorer 的包裝（含 Track 4 依語言組合拆分）
data/                         組員李哲瑋提供的 Transformer dev 結果（第三輪實驗）
  transformer_track_summary.csv         各 Track 3 個 seed 的平均與標準差
  transformer_seed_audit.csv            每個 seed 的官方分數與錯誤數（含官方核對欄位）
  transformer_track4_language_pairs.csv Track 4 依語言組合（取自小組簡報）
results/                      已跑好的 dev 結果（重跑會覆寫）
requirements.txt
```

官方資料與評分程式（GPL-3.0）沒有放進壓縮檔，請依下方步驟從官方 GitHub 取得。

## 執行步驟

```bash
# 1. 安裝套件（Python 3.10 以上）
pip install -r requirements.txt

# 2. 取得官方資料與評分程式
git clone https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI.git

# 3. 跑四個 Track（約 1 分鐘）
python src/dico_baseline.py --official_repo SemEval-2027-Task-2-DiCo-NLI --ablation

# 4. 產生和 Transformer 的比較表
python src/compare_with_transformer.py
```

常用參數：

| 參數 | 用途 |
|---|---|
| `--tracks 1 4` | 只跑指定的 Track |
| `--ablation` | 加跑 Track 1 特徵消融實驗，輸出 `results/ablation_track1.csv` |
| `--tune` | 用 5-fold GroupKFold 重新挑 C（Track 4 約需 10 分鐘以上） |
| `--predict 1=test_track1.csv` | 官方 test 釋出後，產生 test 預測檔（見下方說明） |
| `--out_dir DIR` | 輸出資料夾，預設為本資料夾的 `results/`（不受執行位置影響） |

## 方法

1. **分開編碼**：text1、text2 各自用同一個 TF–IDF 轉成向量 v₁、v₂（word 1–2 gram + char_wb 2–5 gram，sublinear tf）。
2. **方向特徵**：`[v₁, v₂, v₁ − v₂, v₁ ⊙ v₂]`。若只把兩段文字串接成一個 bag-of-words，交換前提與假設後特徵不變，模型無法分辨 FORWARD 與 BACKWARD（見下方消融實驗）。
3. **Logistic Regression**：四分類。C 以訓練集 5-fold GroupKFold 挑選，依 `pair_id` 分組，避免同一組片語的正反向同時出現在訓練與驗證 fold。
4. **雙向推論（sym）**：`p = ½ [ p(A,B) + Rev(p(B,A)) ]`，Rev 把 FWD／BWD 對調，與組員李哲瑋深度模型的推論方式相同。
5. **評分**：預測檔先經官方驗證程式檢查格式，再計算 Weighted F1、SoftCons、HardCons。

Baseline 內部的標籤編號為 `0 FWD、1 BWD、2 EQ、3 NEG`（與 CP2 簡報的標籤對照表相同）。Transformer 程式的順序是 EQ、FWD、BWD、NEG；所有輸出檔都寫文字標籤，跨模組請以 `instance_id` 與文字 `label` 接合。

## 結果（dev）

| Track | C | WF1 | SoftCons | HardCons | 不加雙向推論時 WF1 / HardCons |
|---|---|---|---|---|---|
| 1 英文 | 4 | 0.500 | 0.924 | 0.570 | 0.494 / 0.534 |
| 2 西語 | 64 | 0.511 | 0.928 | 0.585 | 0.506 / 0.534 |
| 3 巴斯克語 | 16 | 0.538 | 0.953 | 0.643 | 0.529 / 0.592 |
| 4 跨語言 | 4 | 0.514 | 0.942 | 0.596 | 0.508 / 0.539 |

Track 4 依語言組合（雙向推論）：en↔es 0.505 / 0.579，en↔eu 0.522 / 0.608，es↔eu 0.515 / 0.601（WF1 / HardCons）。

**Track 1 特徵消融**（雙向推論後）：

| 設定 | WF1 | SoftCons | HardCons |
|---|---|---|---|
| 直接串接 text1+text2（word+char） | 0.417 | 0.531 | 0.314 |
| 分開編碼 [v₁, v₂]（word+char） | 0.511 | 0.888 | 0.567 |
| 分開編碼＋差值，只用 word | 0.467 | 0.906 | 0.527 |
| 分開編碼＋差值，只用 char | 0.523 | 0.917 | 0.592 |
| **分開編碼＋差值，word+char（正式設定）** | 0.500 | 0.924 | 0.570 |

只用 char 在 Track 1 略高，但正式設定採用 word+char，讓四個 Track 使用相同特徵。

## 輸出檔案

每個 Track 在 `results/trackN/` 下產生：

| 檔案 | 內容 |
|---|---|
| `dev_predictions.csv` | 官方提交格式（`instance_id,label`），雙向推論，正式結果 |
| `dev_predictions_plain.csv` | 不加雙向推論的預測，做對照用 |
| `dev_details.csv` | 逐筆明細：原文、真實與預測標籤、四類機率、是否答對、共同詞比例 |
| `scores.json` | 官方完整評分（含各標籤 F1、混淆矩陣）；Track 4 另含語言組合拆分 |
| `official_scorer/` | 官方 scorer 對 `dev_predictions.csv` 的原始輸出（與官方命令列工具相同） |

`results/summary.csv` 彙整四個 Track 的分數。

`dev_details.csv` 的 `word_overlap` 欄位採用 CP2 簡報的共同詞比例定義（轉小寫、依空白切詞）。蔡育維的 `eda.py` 改用正規表示式取詞，遇到標點時兩者數值可能略有不同。

## 與 Transformer 比較

### 分數層級（`results/comparison_vs_transformer.md`）

雙向推論後的 dev 分數；Transformer 為組員李哲瑋第三輪實驗 3 個 seed 的平均（Track 1 DeBERTa-v3-base，Track 2–4 mDeBERTa-v3-base）。差距 = Transformer − LR，單位百分點。

| Track | LR WF1 | Transformer WF1 | 差距 | LR SoftCons | Transformer SoftCons | LR HardCons | Transformer HardCons | 差距 |
|---|---|---|---|---|---|---|---|---|
| 1 英文 | 0.500 | 0.829 | +32.9 | 0.924 | 0.937 | 0.570 | 0.871 | +30.1 |
| 2 西語 | 0.511 | 0.772 | +26.1 | 0.928 | 0.923 | 0.585 | 0.830 | +24.5 |
| 3 巴斯克語 | 0.538 | 0.733 | +19.5 | 0.953 | 0.907 | 0.643 | 0.794 | +15.2 |
| 4 跨語言 | 0.514 | 0.747 | +23.3 | 0.942 | 0.886 | 0.596 | 0.787 | +19.1 |

- Transformer 在 WF1 與 HardCons 全面領先，差距在英文最大、巴斯克語最小。
- 四個 Track 的 LR 都低於 Transformer 表現最差的 seed（例如 Track 3：LR WF1 0.538，Transformer 最差 seed 0.721），差距不是 seed 變異造成的。
- 錯誤數量：Track 1 的 277 組可逆配對中，LR 有 119 組沒有兩個方向都答對，Transformer 平均 36 組。
- LR 的 SoftCons 在 Track 2–4 反而較高：SoftCons 只看兩個方向的預測是否相容、不管對錯，因此比較模型應以 WF1 與 HardCons 為主。
- 評估設定差異：Transformer 每個 run 在 dev 上挑最佳 epoch，dev 分數會略為偏高；LR 的 C 只用訓練集交叉驗證挑選，沒有用到 dev。這個影響遠小於兩者的差距，不影響結論。
- LR 最弱的是 NEGATIVE_OTHER（Track 1 召回率 0.198，見 `results/track1/scores.json`）。

### 逐筆比較（`compare_models.py`）

取得組員的 dev 逐筆預測檔（`instance_id,label`）後執行：

```bash
python src/compare_models.py --official_repo SemEval-2027-Task-2-DiCo-NLI --track 1 \
    --pred "TF-IDF+LR=results/track1/dev_predictions.csv" \
    --pred "DeBERTa-v3=path/to/deberta_track1_dev.csv"
```

報告內容包含官方分數、各標籤 F1、FWD／BWD 方向錯誤、依共同詞比例分組的錯誤率，以及逐筆對照與 McNemar 檢定，並另存逐筆合併的 CSV。
`results/example_comparison_track1_plain_vs_sym.md` 是用本模型「有無雙向推論」做的範例輸出。

## 產生 test 預測

官方 test 檔釋出後（需有 `instance_id,text1,text2` 欄位）：

```bash
python src/dico_baseline.py --official_repo SemEval-2027-Task-2-DiCo-NLI --tracks 1 \
    --predict 1=path/to/test_track1.csv
```

程式會用 train + dev 重新訓練（C 不變），輸出 `results/track1/test_predictions.csv`。

## 可重現性

Logistic Regression（lbfgs）與 GroupKFold 都沒有隨機性，重跑結果完全相同；`results/` 內的數字可用上方指令重現。

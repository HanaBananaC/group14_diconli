# DiCo-NLI 組員 D：模型訓練（Week 12）

## 1. Starter Kit 架構研究結論

- 官方 `starter_kit/main.py` 只是參數檢查 + Optuna 入口，實際訓練在 `src/trainer/`（trainer.py、data_reader.py、model.py 等）。
- **目前 GitHub 上 `src/` 只有空的 `__init__.py`，`main.py` 會在 `from src.trainer.trainer import Trainer` 失敗，無法直接執行。**
  → 本資料夾的 `dico_train.py` 是自足版本：讀官方 CSV、fine-tune、輸出 `instance_id,label`、呼叫官方 scorer。
- 官方 scorer（repo 根目錄 `evaluation_functions/`）可正常使用，已整合進訓練流程。
- 官方 main.py 的超參數限制（之後若官方補齊程式可直接沿用）：lr ∈ {1e-6 … 1e-4}、batch 為 8 的倍數且 ≤64、epoch 1–10、dropout 0–0.5、warmup 0–0.1。

## 2. 資料重點

| | Track 1/2/3 | Track 4 |
|---|---|---|
| Train | 3,042 | 18,252（6 種語言組合 × 3,042） |
| Dev | 660 | 3,960 |

- 欄位：`instance_id, pair_id, text1_lang, text2_lang, text1, text2, label`；`reference.csv` 多一欄 `reverse_pair_id`。
- 標籤（Track 1 train）：FORWARD 881 / BACKWARD 881 / EQUIVALENCE 802 / NEGATIVE_OTHER 478，大致平衡。
- **訓練集已同時包含原向與反向（`__original` / `__flipped`）**，所以「把句子對調」的資料擴增已經內建，改善一致性要靠別的方法（見第 4 節）。
- 句子很短：一對句子最長 22 個字、99% ≤ 14 字 → `max_length 64` 足夠（starter kit 預設 256 是浪費）。
- **規則：不可用 PhrasIS 原始資料訓練**；外部資料可以，但要寫進系統論文。

## 3. 環境建立

```bash
python3 -m venv dicoNLI && source dicoNLI/bin/activate
pip install -r requirements.txt          # 有 CUDA 時先裝對應版本的 torch
git clone https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI.git
mkdir -p data && cd data
unzip ../SemEval-2027-Task-2-DiCo-NLI/final_data/final_data_train.zip
unzip ../SemEval-2027-Task-2-DiCo-NLI/final_data/final_data_dev.zip
cd ..
```
目錄結構：`data/final_data/{train,dev}/…csv`、`SemEval-2027-Task-2-DiCo-NLI/`（給 scorer 用）。

不連網的 smoke test（驗證流程，分數無意義）：
```bash
python make_tiny_model.py data/final_data tiny_bert
python dico_train.py --track 1 --model tiny_bert --epochs 1 --sym_infer --out_root runs_smoke
```

## 4. 預訓練模型選擇

| Track | 最終採用 | 第一輪對照 | 理由 |
|---|---|---|---|
| 1 英文 | `microsoft/deberta-v3-base` | `answerdotai/ModernBERT-base` | pilot 論文最佳（WF1 0.75 / Soft 0.84 / Hard 0.79）；ModernBERT 是官方預設；第一輪 DeBERTa WF1 0.850 遠高於 ModernBERT 0.740 |
| 2 / 3 / 4 | `microsoft/mdeberta-v3-base` | `xlm-roberta-base` | **ModernBERT、DeBERTa-v3、BERT 都只有英文，處理不了西語／巴斯克語**，必須用多語模型；第一輪 T4 mDeBERTa WF1 0.750 遠高於 XLM-R 0.610 |

GPU 記憶體 ≥ 24GB 可再試 `xlm-roberta-large`（lr 改 1e-5）。

## 5. 超參數（第一輪）

| 參數 | 值 | 說明 |
|---|---|---|
| learning rate | 2e-5 | base 模型常用值；large 模型用 1e-5 |
| batch size | 32 | 記憶體不夠時用 16 + `--grad_accum 2` |
| epochs | 5 | 每 epoch 都評估 dev，自動保留最佳 epoch |
| max_length | 64 | 依資料長度統計 |
| weight decay | 0.01 | |
| warmup | 0.1 | 線性 warmup 後線性遞減 |
| seed | 42 | 最終結果用 3 個 seed 取平均 |

## 6. Fine-tuning 流程

1. 讀 train / dev → tokenizer 把 `(text1, text2)` 編成句對 → `AutoModelForSequenceClassification`（4 類）。
2. AdamW + linear warmup，每個 epoch 跑 dev：輸出預測 CSV → 官方 scorer 算 WF1 / SoftCons / HardCons。
3. 依 `--select_by`（預設 weighted_f1）保留最佳 epoch 的預測（與 `--save_model` 時的模型）。
4. 所有設定寫入 `runs/<run>/config.json`，逐 epoch 指標寫入 `metrics.json`，總表追加到 `runs/experiments.csv`（= 模型參數紀錄）。
5. 評測期（2027/1/10 起）拿到 `participant_unlabeled.csv` 後加 `--test_path`，輸出 `test_predictions.csv` 交給 E。

### 改善方向一致性的兩個方法
- **雙向推論 `--sym_infer`**：預測時同時跑 (A,B) 與 (B,A)，把後者機率做 FORWARD↔BACKWARD 對調後平均。平均後，只要預測落在三個可反轉標籤（EQUIVALENCE / FORWARD / BACKWARD），兩個方向的預測必定互為反轉；但若模型對可反轉句對預測 NEGATIVE_OTHER（雙向都會是 NEGATIVE_OTHER，而 NEGATIVE_OTHER 沒有反轉關係），該對仍算不一致，**所以 SoftCons 不一定是 1**（第一輪各 epoch 實測約 0.81–0.99）。每次訓練都會同時記錄有／無 sym 的分數（`sym_` 前綴），不用另外重訓。
- **一致性損失 `--cons_weight λ`**：訓練時加上 KL(p(A,B) ‖ Rev(p(B,A)))，讓模型本身就學會一致，而不是只靠推論技巧。

⚠️ 雙向推論提高 SoftCons 有一部分是推論方式本身造成的，報告時要和單向結果並列說明，比較重點放在 WF1 和 HardCons。

## 7. 實驗矩陣（`run_week12.sh`）

| ID | Track | 模型 | 一致性方法 |
|---|---|---|---|
| E0 | 1 | DeBERTa-v3-base | 無（＋自動記錄 sym） |
| E1 | 1 | ModernBERT-base | 無 |
| E2a/b | 1 | DeBERTa-v3-base | λ=0.5 / 1.0 + sym |
| M0 | 4 | XLM-R-base | 無 |
| M1 | 4 | mDeBERTa-v3-base | 無 |
| M2 | 4 | XLM-R-base | λ=0.5 + sym |

第二輪見第 9 節。

## 8. 第一輪結果（seed 42、5 epochs、依 WF1 挑最佳 epoch）

格式：單向 WF1 / SoftCons / HardCons｜雙向 sym WF1 / SoftCons / HardCons

| 實驗 | 最佳 ep | 單向 | 雙向 sym |
|---|---|---|---|
| T1 DeBERTa-v3-base | 5 | 0.850 / 0.885 / 0.856 | 0.837 / 0.917 / 0.870 |
| T1 ModernBERT-base | 5 | 0.740 / 0.801 / 0.729 | 0.762 / 0.928 / 0.812 |
| T1 DeBERTa + λ=0.5 | 2 | 0.850 / 0.903 / 0.870 | 0.843 / 0.950 / 0.892 |
| T1 DeBERTa + λ=1.0 | 4 | 0.826 / 0.863 / 0.823 | 0.838 / 0.913 / 0.866 |
| T4 XLM-R-base | 4 | 0.610 / 0.762 / 0.605 | 0.614 / 0.844 / 0.647 |
| T4 mDeBERTa-v3-base | 5 | 0.750 / 0.836 / 0.759 | 0.750 / 0.891 / 0.789 |
| T4 XLM-R + λ=0.5 | 3 | 0.633 / 0.727 / 0.599 | 0.644 / 0.817 / 0.658 |

觀察：DeBERTa ≫ ModernBERT；mDeBERTa ≫ XLM-R；λ=0.5 優於 λ=1.0；一致性分數多在前 1–2 個 epoch 最高，之後隨訓練下降。單一 seed，差距 1–2 點可能是隨機波動。

## 9. 第二輪（筆記本第 9–11 格）

3 epochs × seed 42/43/44，比較平均 ± 標準差：

| ID | Track | 模型 | 一致性方法 |
|---|---|---|---|
| R2-E0 | 1 | DeBERTa-v3-base | 無 |
| R2-E2a | 1 | DeBERTa-v3-base | λ=0.5 + sym |
| R2-E2c | 1 | DeBERTa-v3-base | λ=0.3 + sym |
| R2-M1 | 4 | mDeBERTa-v3-base | 無 |
| R2-M3 | 4 | mDeBERTa-v3-base | λ=0.5 + sym |

## 10. 交給 E 的檔案
- `runs/<run>/dev_pred_best.csv`（官方提交格式 `instance_id,label`）
- `runs/<run>/config.json`、`metrics.json`、`scores_*/scores.json`（含混淆矩陣與 pair-level 錯誤）
- `runs/experiments.csv`（所有實驗總表）

## 11. 第三輪：機率後處理分析（`run_round3.sh`、筆記本第 13–17 格）
`dico_train.py` 現在每個 epoch 會多存 `dev_probs_ep{n}.npz`（單向與雙向機率），有 `--test_path` 時另存 `test_probs_best.npz`。
`analyze_probs.py` 讀這些機率，不用重新訓練，就能做三件事：

1. **Seed 集成**：3 個 seed 的機率取平均，與各單一 seed 比較
2. **NEGATIVE_OTHER 偏移**：把 log p(NEG) 減去 b 再取 argmax。官方 scorer 只要把可反轉的句對判成 NEG，SoftCons 就算失敗，所以減少誤判 NEG 可能同時提高 WF1 和一致性
   - 在完整 dev 上挑 b 再報 dev 分數會偏樂觀，所以另外依 `pair_id` 把 dev 切成兩半：一半挑 b、另一半評估，重複 20 次，取平均增益（`cv.csv`）
3. **依語言組合拆分數**：Track 4 分成 en↔es、en↔eu、es↔eu

| 組 | Track | 模型 | 設定 | seeds |
|---|---|---|---|---|
| R3-T1 | 1 | DeBERTa-v3-base | λ=0.3 + sym，3 epochs | 42/43/44 |
| R3-T2 | 2（ES） | mDeBERTa-v3-base | sym，5 epochs | 42/43/44 |
| R3-T3 | 3（EU） | mDeBERTa-v3-base | sym，5 epochs | 42/43/44 |
| R3-T4 | 4 | mDeBERTa-v3-base | sym，4 epochs | 42/43/44 |

每個 Track 的輸出存在 `analysis/t{n}/`：`summary.json`、`sweep.csv`、`cv.csv`、`by_lang.csv`、`dev_pred_ens.csv`。
**判斷原則**：只有 `cv.csv` 的平均增益明顯大於 0，才把集成或偏移放進正式系統；如果採用集成，要依官方規定在 metadata 中申報。

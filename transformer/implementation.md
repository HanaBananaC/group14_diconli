# DiCo-NLI 第三輪：重跑指令與實作說明（組員 D・李哲瑋）

## 1. 檔案清單

| 檔案 | 用途 |
|---|---|
| `dico_train.py` | 訓練、推論、呼叫官方 scorer（單一檔案即可執行） |
| `analyze_probs.py` | 讀各 seed 存下的機率：seed 集成、NEG 偏移掃描、語言組合拆分 |
| `run_round3.sh` | 第三輪全部 12 個 run 加分析的一鍵指令 |
| `transformer_colab.ipynb` | 實際執行用的 Colab 筆記本，保留執行輸出（第 13–19 節是第三輪、CodaBench 提交與打包給 E） |
| `make_tiny_model.py` | 產生極小測試模型，給 README 的 smoke test 用 |
| `requirements.txt` | 套件版本 |
| `README.md` | 第一到第三輪的完整紀錄 |

## 2. 環境

```bash
pip install -r requirements.txt
git clone https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI.git   # 官方 scorer 與資料
mkdir -p data && cd data && unzip -o -q ../SemEval-2027-Task-2-DiCo-NLI/final_data/final_data_train.zip \
  && unzip -o -q ../SemEval-2027-Task-2-DiCo-NLI/final_data/final_data_dev.zip && cd ..
```

- 解壓後資料在 `data/final_data/{train,dev}/dico_nli_{split}_track{N}_participant_labeled.csv`；dev 另需 `_reference.csv`，給 scorer 用。
- 需要 GPU。Colab T4 上每個 run 約 5–15 分鐘。
- Colab 若出現 protobuf VersionError，先執行 `pip install -U "protobuf>=7.36.1"`。

## 3. 重跑指令

一次跑完全部（4 個 Track × seed 42/43/44，最後做分析）：

```bash
OUT=runs/round3 bash run_round3.sh
```

只跑單一設定（以 Track 1 seed 42 為例）：

```bash
C='--lr 2e-5 --batch_size 32 --max_length 64 --wd 0.01 --warmup 0.1 --sym_infer'
python dico_train.py --track 1 --model microsoft/deberta-v3-base  $C --epochs 3 --cons_weight 0.3 --seed 42 --out_root runs/round3
python dico_train.py --track 2 --model microsoft/mdeberta-v3-base $C --epochs 5 --seed 42 --out_root runs/round3
python dico_train.py --track 3 --model microsoft/mdeberta-v3-base $C --epochs 5 --seed 42 --out_root runs/round3
python dico_train.py --track 4 --model microsoft/mdeberta-v3-base $C --epochs 4 --seed 42 --out_root runs/round3
```

| Track | 模型 | epochs | λ | sym 推論 |
|---|---|---|---|---|
| 1 | microsoft/deberta-v3-base | 3 | 0.3 | 有 |
| 2 | microsoft/mdeberta-v3-base | 5 | 0 | 有 |
| 3 | microsoft/mdeberta-v3-base | 5 | 0 | 有 |
| 4 | microsoft/mdeberta-v3-base | 4 | 0 | 有 |

共用設定：
- AdamW，lr 2e-5，weight decay 0.01（bias 和 LayerNorm 不做 decay）
- warmup 10% 後線性遞減
- batch 32，max_length 64，梯度裁切 1.0
- 每個 epoch 結束後評估 dev，挑**雙向推論下官方 weighted F1 最高**的那個 epoch

要產生 test 預測，加上 `--test_path <participant_unlabeled.csv>`。程式會在最佳 epoch 輸出 `test_predictions.csv`。

## 4. 標籤反轉（Rev）

標籤順序是 `[EQUIVALENCE, FORWARD_ENTAILMENT, BACKWARD_ENTAILMENT, NEGATIVE_OTHER]`。

把句子對 (A,B) 換成 (B,A) 時，FORWARD 和 BACKWARD 互換，其餘兩個不變：

```python
REV_PERM = [0, 2, 1, 3]        # Rev(p) = p[:, REV_PERM]
```

## 5. Loss

每個 batch 同時編碼正向 (A,B) 和反向 (B,A)，見 `make_collate`。

**λ = 0（Track 2–4）**：只用正向的 cross-entropy。

```
L = CE(f(A,B), y)
```

**λ > 0（Track 1，λ = 0.3）**：

```
CE  = ½ [ CE(f(A,B), y) + CE(f(B,A), Rev(y)) ]          # 反向輸入用反轉後的金標監督，等於即時資料擴增
KL  = ½ [ KL(p(A,B) ‖ Rev p(B,A)) + KL(Rev p(B,A) ‖ p(A,B)) ]   # 對稱 KL，只看模型自己的兩個預測，不需金標
L   = CE + λ · KL
```

對應的程式碼：

```python
def consistency_kl(lf, lr):
    lp_f = F.log_softmax(lf, -1)
    lp_r = F.log_softmax(lr, -1)[:, REV_PERM]
    return 0.5 * (F.kl_div(lp_f, lp_r, log_target=True, reduction="batchmean")
                  + F.kl_div(lp_r, lp_f, log_target=True, reduction="batchmean"))

# 訓練迴圈內
ce = F.cross_entropy(lf, y)
if args.cons_weight > 0:
    lr_ = logits_of(model, bt["rev"], device)
    ce  = 0.5 * (ce + F.cross_entropy(lr_, torch.tensor(REV_PERM, device=device)[y]))
    loss = ce + args.cons_weight * consistency_kl(lf, lr_)
```

`metrics.json` 的 history 會分別記錄每個 epoch 的 `ce` 和 `kl`。

## 6. 雙向推論（`--sym_infer`）

```
p_sym(A,B) = ½ [ p(A,B) + Rev p(B,A) ]      →  argmax
```

```python
pf = F.softmax(model(A,B), -1)
pr = F.softmax(model(B,A), -1)[:, REV_PERM]
p_sym = 0.5 * (pf + pr)
```

- 這個做法保證 (A,B) 和 (B,A) 的預測互為反轉，所以 EQ/FWD/BWD 之間不會出現矛盾。
- 但如果某一對被預測成 NEGATIVE_OTHER，官方 SoftCons 仍算這對不一致，所以 SoftCons 不會等於 1。
- 不論有沒有開 `--sym_infer`，每個 epoch 都會同時記錄單向分數（無前綴）和雙向分數（`sym_` 前綴）。這個開關只決定兩件事：挑最佳 epoch 時用哪一種分數，以及 test 預測要輸出哪一種。

## 7. 每個 run 的輸出（`runs/round3/<run 名稱>/`）

| 檔案 | 內容 |
|---|---|
| `config.json` | 全部參數 |
| `metrics.json` | 每個 epoch 的 loss/ce/kl 與官方分數；`best` 是最佳 epoch |
| `dev_pred_best.csv` | 最佳 epoch 的 dev 預測（`instance_id,label`） |
| `dev_pred_{sym_}ep{n}.csv` | 每個 epoch 的單向和雙向預測 |
| `dev_probs_ep{n}.npz` | 每個 epoch 的機率（`ids`、`plain`、`sym`），給 `analyze_probs.py` 使用 |
| `scores_{sym_}ep{n}/` | 官方 scorer 的原始輸出 |
| `../experiments.csv` | 所有 run 的總表 |

## 8. 第三輪結果（dev，雙向推論，3 個 seed 的平均 ± 標準差）

| Track | WF1 | SoftCons | HardCons |
|---|---|---|---|
| 1 | 0.829 ± 0.016 | 0.937 ± 0.019 | 0.871 ± 0.025 |
| 2 | 0.772 ± 0.013 | 0.923 ± 0.020 | 0.830 ± 0.013 |
| 3 | 0.733 ± 0.016 | 0.907 ± 0.011 | 0.794 ± 0.016 |
| 4 | 0.747 ± 0.008 | 0.886 ± 0.015 | 0.787 ± 0.015 |

- **CodaBench dev 提交**：四個 Track 都用 seed 42，macro4 為 0.7757。
- **seed 集成**：和單一 seed 的平均差不到 ±0.02，沒有採用。
- **NEG 偏移**：交叉驗證後，WF1 的提升約為 0。若改成優先提高 HardCons，WF1 會掉 1–3 分。預設不調整（b = 0）。

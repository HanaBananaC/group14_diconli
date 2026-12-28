# DiCo-NLI｜細粒度自然語言推論的方向一致性

長庚大學深度學習期末專題，第 14 組。研究以 [SemEval 2027 Task 2 DiCo-NLI](https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/) 為任務，判斷有順序的片語對屬於等價（EQ）、正向蘊含（FWD）、反向蘊含（BWD）或其他關係（NEG），並檢查交換片語後的預測相容性。四軌涵蓋英文、西班牙語、巴斯克語與跨語言配對。

## 方法與結果

基準模型採 TF-IDF 搭配邏輯斯迴歸。Transformer 在英文採 DeBERTa-v3-base，其餘三軌採 mDeBERTa-v3-base。最終四軌均使用雙向推論，英文軌另使用對稱 KL 一致性損失（λ = 0.3）。

| Dev 軌別 | 基準 WF1 | 基準 SoftCons | 基準 HardCons | Transformer WF1 | Transformer SoftCons | Transformer HardCons |
|---|---:|---:|---:|---:|---:|---:|
| 英文 | 0.500 | 0.924 | 0.570 | 0.829 ± 0.016 | 0.937 ± 0.019 | 0.871 ± 0.025 |
| 西班牙語 | 0.511 | 0.928 | 0.585 | 0.772 ± 0.013 | 0.923 ± 0.020 | 0.830 ± 0.013 |
| 巴斯克語 | 0.538 | 0.953 | 0.643 | 0.733 ± 0.016 | 0.907 ± 0.011 | 0.794 ± 0.016 |
| 跨語言 | 0.514 | 0.942 | 0.596 | 0.747 ± 0.008 | 0.886 ± 0.015 | 0.787 ± 0.015 |

兩類模型均採雙向推論。Transformer 為第三輪 seed 42、43、44 的平均 ± 樣本標準差。WF1 涵蓋四類標籤，SoftCons 與 HardCons 的分母為可逆配對數。四軌 Transformer 的 WF1 及 HardCons 均高於基準模型，NEG 召回率則為每軌四類中最低。完整分數與差值見 [官方評分比較表](outputs/official_model_comparison.csv)，方向錯誤見 [四軌混淆矩陣](outputs/round3_confusion_matrices.png)。

## 檔案

| 路徑 | 內容 |
|---|---|
| [preprocessing/](preprocessing/) | Colab 前處理、四軌標籤與切分驗證、清理後的 Dev CSV。 |
| [baseline/](baseline/) | TF-IDF 與邏輯斯迴歸、分組調參、英文特徵消融和模型比較。 |
| [transformer/](transformer/) | Transformer 訓練、三輪預測、第三輪機率檔及 Colab 重現流程。 |
| [evaluation/](evaluation/) | 官方評分入口、各輪預測與評分重算。 |
| [eda/](eda/) | 統計文字特徵、分組錯誤率與代表例，含四軌分析輸出。 |
| [outputs/](outputs/) | 基準及三輪 Transformer 評分、逐筆與配對錯誤、混淆矩陣。 |

儲存庫收錄期末程式、正式預測與實驗結果。Colab 和評分程式使用的 ZIP 保留原名。

## 重現方式

建議使用 Python 3.10 以上。以下指令從本儲存庫根目錄執行。官方 Train／Dev 與評分器使用此固定版本。

```bash
git clone https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI.git official-dico-nli
git -C official-dico-nli checkout 2c3e909bfa263a583976d30e2f3fcfc43fedff20
```

EDA 所附的官方 Train／Dev ZIP 可供離線重跑。資料來源及條款見 [官方資料說明](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI/tree/2c3e909bfa263a583976d30e2f3fcfc43fedff20/final_data) 與 [上游授權](eda/data/LICENSE.upstream)。

### 重算保存的預測及 EDA

```bash
python evaluation/evaluate_diconli.py --official official-dico-nli --archive evaluation/input/transformer_round3_predictions.zip --output-dir recheck/transformer
python evaluation/reproduce_round12.py --official official-dico-nli --archive transformer/archives/transformer_rounds_1_2_predictions.zip --out recheck/round12
python eda/eda.py --items --out recheck/eda
```

評分輸出請使用新的目錄。基準模型分數可從 [四軌預測 ZIP](evaluation/input/baseline_dev_predictions.zip) 解出各檔，使用評分程式的 `--predictions` 與 `--track` 逐軌核對。重繪混淆矩陣前先安裝 `matplotlib`，再執行 `python evaluation/plot_confusion_matrices.py`。

### 前處理與訓練

- **前處理**：在 Colab 開啟 [前處理 Notebook](preprocessing/preprocessing_colab.ipynb)，準備官方 Train／Dev ZIP，依序執行切分與標籤核對、UTF-8 輸出及 DataLoader 驗證。
- **基準模型**：安裝 `baseline/requirements.txt` 後執行 `python baseline/src/dico_baseline.py --official_repo official-dico-nli --out_dir recheck/baseline --ablation`。四軌正式 C 為 4、64、16、4。
- **Transformer**：依 [實作說明](transformer/implementation.md) 設定套件與資料，在 [Colab](transformer/transformer_colab.ipynb) 或 Linux 執行 GPU 訓練。Bash 入口為 `transformer/run_round3.sh`。
- **後處理**：安裝 NumPy、pandas。將 `eda/data/final_data_dev.zip` 解壓至 `data/`，執行 `python transformer/reproduce_round3.py --official official-dico-nli --data-dir data/final_data --out recheck/postprocessing`。

## 評估範圍

本報告使用官方 Dev。Transformer 依 Dev 選最佳 epoch，模型泛化仍需獨立測試集驗證。[CodaBench](https://www.codabench.org/competitions/18038/) Dev 提交 1093469 採四軌 seed 42，四軌等權 WF1、SoftCons、HardCons 依序為 0.775689、0.913959、0.822202。


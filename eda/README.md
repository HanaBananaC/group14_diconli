# DiCo-NLI 探索式資料分析與第三輪誤判分析
第 14 組　蔡育維 B1328007

## 簡報與分工

本資料夾可以單獨使用。slides 內的 PowerPoint 和 PDF 對應全組簡報第 10 到 18 頁，依序替換原有九頁即可。PowerPoint 內有講者備註與資料來源。canva 資料夾提供同一版的 16:9 逐頁 PNG，適合保留完整排版。只需採用其中一種格式。

分析涵蓋四軌。簡報聚焦 Track 1，使用英文訓練集描述資料特徵，以英文驗證集分析第三輪模型錯誤。第 11 頁是教學假設，第 12 頁是量詞例句，第 15 至 18 頁才是實測結果。

## 離線重跑

請先完整解壓縮。使用 Python 3.10 以上與標準函式庫即可，無須 GPU 或重訓。從全組根目錄執行

    python3 eda/eda.py --items --out eda/recheck

如果單獨取出 eda 資料夾，從該目錄執行

    python3 eda.py --items --out recheck

移除 --items 可略過四軌逐筆明細。預設輸出位置是 eda/results，建議使用 --out 另存核對結果。瀏覽器可直接開啟 results/charts.html 查看四軌統計。程式產生 HTML 和 CSV，投影片與 canva 圖片另存於 slides。

## 輸入資料與版本

- 官方資料放在 data/final_data_train.zip 和 data/final_data_dev.zip。程式會驗證兩檔的 SHA-256。若全組已備妥 official-dico-nli/final_data 中的兩個 ZIP，會優先使用。刪除資料檔後才需要連網下載缺檔。可用 --data 指定目錄。
- 官方資料來源 https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI/tree/2c3e909bfa263a583976d30e2f3fcfc43fedff20/final_data
- 整組版優先讀取 evaluation/input 下的 transformer_round3_predictions.zip 與 transformer_round3_evaluation_results.zip。單獨執行時讀取本目錄內相同內容的 transformer_round3_predictions.zip 和 transformer_round3_evaluation_results.zip。可用 --predictions 和 --audit 指定其他路徑。
- 每個 Track 的 seed 42、43、44 各有一份 predictions.csv。以 instance_id 一對一連接 reference.csv，不以資料列順序配對。缺少、重複或多餘的 ID 都會中止分析。真實標籤只用來計分與核對。程式逐筆比對誤判清單，再檢查混淆矩陣、配對錯誤、WF1 與 HardCons。SoftCons 引用評分紀錄，未在本程式另行實作官方評分器。

## 統計表與頁面對照

| 檔案 | 用途 |
|---|---|
| eda.csv | 第 10、11 頁。每一類的樣本數、占比、平均共同詞比例及詞數。 |
| train_length.csv、train_quartiles.csv | 第 14 頁。英文訓練集分開統計前提和假設，並依真實標籤計算四分位數。 |
| group_rates.csv | 第 15 至 17 頁。依類別、總詞數、共同詞比例分組。error_rate 為平均錯誤率，seed_rate_sd 為三個種子錯誤率的樣本標準差，兩者都是 0 到 1 的比例。always_wrong 為三次都判錯的樣本數。 |
| examples.csv | 第 18 頁。配對 0001781、0000994 及其他查核案例的片語、正反向 ID、真值與三次預測。 |
| round3_scores.csv | 各軌三個種子的 WF1、SoftCons、HardCons，以及平均值和樣本標準差。 |
| checks.csv | 12 組 ID、誤判次數、混淆矩陣及配對錯誤核對紀錄。 |
| track1_joined.csv 至 track4_joined.csv | 加上 --items 時輸出，保留每個樣本的三個預測標籤。 |

## 計算與解讀

1. 長度按空白切詞。第 14 頁以單段為單位，6,084 段中有 3,713 段為 2 或 3 詞。第 16 頁則將同一題的前提和假設詞數相加，分成 1 至 4、5 至 7、8 詞以上。
2. 共同詞比例 J 為相異詞集合交集的大小除以聯集的大小。英文轉小寫，去除標點並保留詞內撇號。低組 J < 1/3，中組 1/3 ≤ J < 2/3，高組 J ≥ 2/3。這是本次分析的分組方式。跨語言的字面重疊無法直接代表語意相似度。
3. 每個組別的誤判次數除以該組樣本數的三倍，即為三個種子的平均錯誤率。各次實驗使用同一批驗證樣本，合計 1,980 次預測對應 660 筆英文樣本。這些分組只能描述關聯，無法單獨證明因果。
4. 第三輪英文驗證集使用 DeBERTa-v3-base、λ=0.3、雙向推論，訓練 3 個 epoch。依組員 D 的三輪實驗彙整，以三個 seed 的平均與樣本標準差報告。WF1 為 0.829 ± 0.016。CodaBench 採 seed 42，WF1 為 0.847。逐筆錯誤率來自標籤比較，不能用 1 減 WF1 代替。
5. 三次合計 338 次誤判，其中 124 次的真實標籤為 NEG，另有 104 次為其他類別被預測成 NEG。兩者是混淆矩陣的不同方向。高重疊組中 28 次誤判有 18 次來自語意等價，共 3 組配對在兩種順序和三個種子下都判錯。

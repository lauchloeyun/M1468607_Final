# 結合強健型與脆弱型浮水印之文字影像來源追蹤與竄改定位機制

高等密碼學期末專題　劉帩妘

這次我以 UAW 為基礎，在底紋的銜接處加入檢查標籤。以獎狀為例，原本的 UAW 可以讀出文件編號，但如果有人改了日期或名次，還是看不出哪裡被改過。加入標籤後，程式會逐塊比對，並用紅框標出不相符的位置。

[技術報告](report/期末報告.pdf) ｜ [程式示範](Demo.ipynb) ｜ [實驗紀錄](results/cases.csv)

## 執行方式

我使用 Python 3.12。請在 Demo.ipynb 所在的資料夾開啟終端機，依序執行以下指令。

```bash
python -m pip install -r requirements.txt
python -m notebook Demo.ipynb
```

開啟後從第一格開始依序執行即可。原始獎狀放在 `Test_Data/original`，50 組設定和 150 個 AI 重繪區域都放在 `Test_Data/samples.npz`。程式會還原測試影像，重新計算結果並寫入 `results/cases.csv`，不需要另外下載模型。

要執行 8 項功能測試，請在同一個資料夾執行 `python -m unittest tests.verify -v`。如果想另外產生 AI 改圖，所需套件和操作方式放在 `optional/`。

## 實驗結果

我用同一張獎狀比較 UDUP、UAW 和加入標籤的 UAW，每種方法各測試 50 張。原本的 UAW 和加入標籤的版本都能正確讀出 50 張的文件編號。只有加入標籤的版本支援竄改定位，50 張都找對了被修改的區塊，區塊 F1 為 1.000，平均像素 F1 為 0.640。未修改的底圖有 1 張，沒有誤報。

這次只測試一張獎狀和一種 AI 模型。壓縮或縮放也可能讓標籤不相符，功能測試通過不代表已經證明安全性。

## 來源與使用說明

底紋和編號讀取方法取自 [UAW 作者公開的程式](https://github.com/yfjn/UAW/tree/4d1ba08f760ab47d03551f35f1198da8783f6154)。我提出在底紋銜接處加上標籤，並設計三種方法的比較實驗。Claude 和 OpenAI Codex 協助程式撰寫、實驗及報告整理。參考論文為 [UAW](https://doi.org/10.1109/TDSC.2026.3695161) 和 [UDUP](https://doi.org/10.1145/3581783.3613768)。

獎狀已遮住姓名，僅供課程評分使用，請勿公開轉載。`UAW_Tag/demo_key.bin` 是示範金鑰，請勿用來保護真實文件。

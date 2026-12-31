結合強健型與脆弱型浮水印之文字影像來源追蹤與竄改定位機制
高等密碼學期末專題　劉帩妘

[程式示範](Demo.ipynb) ｜ [實驗紀錄](results/cases.csv)

影片 [https://youtu.be/OfEbySwzVgc](https://youtu.be/OfEbySwzVgc)

嵌入時，程式先依照 64 位元的文件編號，把兩種 UAW 底紋鋪在獎狀的淺色背景上。我沿用底紋的分塊方式，以每個 30×30 像素的區塊為單位，將區塊內容、位置、尺寸、邊緣標記和文件編號一起用金鑰做 HMAC-SHA-256 運算，取前 128 位元當作檢查標籤，藏在區塊外圈的最低有效位元。

驗證時，程式先讀出文件編號，再逐塊重算標籤，跟圖片裡存的標籤比對。哪一塊對不上，就依照那一塊的座標畫出紅框。這個過程只需要待驗證的圖片和金鑰。到了評估階段，我才用修改前的底圖逐像素比對，確認程式有沒有找對位置。

執行方式
我使用 Python 3.12。下載完整專案後，在 Demo.ipynb 所在的資料夾開啟終端機，依序執行以下指令。
python -m pip install -r requirements.txt
python -m notebook Demo.ipynb
我用同一張獎狀比較 UDUP、UAW 和加入標籤的 UAW，每種方法各測試 50 張。原本的 UAW 和加入標籤的版本都能正確讀出 50 張的文件編號。三種方法中，只有加入標籤的版本支援竄改定位，50 張都找對了被修改的區塊。區塊 F1 為 1.000，平均像素 F1 為 0.640。那張沒有修改過的加標籤底圖也通過驗證，沒有誤報。

研究限制
這次只用一張獎狀和 Stable Diffusion 1.5 做局部重繪。即使只改到一個字的一角，程式也會框出整個區塊，所以紅框可能比實際改動的範圍大。

參考論文
F. Yan 等人（2026）。Universal Adversarial Watermarking for Text Image Protection via Template-based Underpainting。這是我這次延伸的研究，底紋及文件編號的嵌入與讀取方法來自 UAW 作者公開的專案。

J. Deng 等人（2023）。Universal Defensive Underpainting Patch: Making Your Text Invisible to Optical Character Recognition。我用這篇提出的單一底紋方法 UDUP 作為比較基準。

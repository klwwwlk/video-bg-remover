# 🎬 影片自動去背工具 Video Background Remover

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/klwwwlk/video-bg-remover/blob/main/VideoBGRemover.ipynb)

貼上 Instagram／社群影片連結（或直接上傳影片），自動偵測並**精準追蹤任何主體**（人物、寵物、物品…），
移除背景後輸出 **MP4、透明 WebM、GIF、PNG 序列、動態 PNG**。介面針對**安卓手機瀏覽器**設計。

## ✨ 功能

| 功能 | 說明 |
|---|---|
| 🔗 貼連結自動下載 | Instagram、Threads、Facebook、TikTok、YouTube、X…（yt-dlp），支援輪播貼文與 cookies 登入 |
| 📤 直接上傳 | 從手機相簿選影片 |
| 🔍 任意主體偵測 | Grounding DINO 開放詞彙偵測：`person`、`dog`、`red cup`… 常用中文（人物、寵物、貓、狗、杯子…）也可 |
| 🎯 精準追蹤 | Meta **SAM 2.1** 影片分割，前後雙向追蹤，物體被遮擋後仍能接回 |
| 👆 點選修正 | 點畫面加「保留點／排除點」，可同時保留多個主體 |
| 🖌️ 筆刷微調 | 綠色筆刷新增、紅色筆刷移除，修正會**自動延伸到前後影格** |
| ⚠️ 可疑影格偵測 | 自動找出主體消失或面積突變的影格，一鍵跳過去檢查 |
| ✂️ 邊緣精修 | Guided filter 髮絲柔邊、邊緣內縮／外擴、自動清除雜點 |
| 💾 多種輸出 | MP4（綠幕／藍幕／白／黑／自訂色／模糊原背景／自訂圖片＋原音）、透明 WebM（VP9 alpha＋原音）、透明 GIF、PNG 序列 ZIP、APNG |

## 🚀 使用方式（Colab，手機也能操作）

1. 點上方 **Open in Colab**
2. **執行階段 → 變更執行階段類型 → T4 GPU**
3. 依序執行兩個儲存格，打開輸出中的 `https://xxxx.gradio.live` 連結（可以傳到手機開）
4. 在網頁上依照 ①→⑤ 操作：

```
① 載入影片 → ② 選主體（自動偵測／點選） → ③ 追蹤全片 → ④ 筆刷修正錯誤影格 → 重新追蹤 → ⑤ 輸出
```

### 精準度小技巧
- 主體被別的東西擋住、轉身、快速移動的影格最容易出錯，追蹤後先看「⚠️ 可疑影格」。
- 在**出錯的第一個影格**修正效果最好；修完再按「重新追蹤」，SAM 2 會把修正當作記憶延伸到整段影片。
- 邊緣有一圈背景殘留 → 「邊緣內縮」調 −1 ~ −3；頭髮被切掉 → 外擴 +1 ~ +2。
- 預設模型為 `large`（最精準）；影片很長時可改 `base_plus` 加速。

### Instagram 需要登入怎麼辦？
IG 常擋未登入或來自雲端主機的請求。若下載失敗：
1. 在電腦（或安卓上的 Firefox）安裝 cookies 匯出擴充功能（例如「Get cookies.txt LOCALLY」），登入 instagram.com 後匯出 `cookies.txt`
2. 在「① 載入影片 → 進階」上傳該檔案再下載

> ⚠️ cookies 等同你的登入憑證，不要分享給別人。也可以先把影片存到手機，再直接上傳。

## 📐 限制
- **MP4 本身不支援透明**，所以 MP4 一定會有背景；要透明請用 WebM／PNG／GIF／APNG。
- GIF 只有「全透明／不透明」兩種狀態，邊緣會比較粗糙；要高品質透明請用 WebM 或 PNG。
- 預設最多處理 300 影格、長邊 720px（Colab 免費 GPU 的記憶體考量），超過時會自動降低 FPS，可在「處理設定」調整。
- 透明 WebM 在 Chrome／Android／剪映／Premiere 等可正確顯示透明；iPhone Safari 不支援 VP9 透明。

## 🧩 架構

```
vbr/
├── downloader.py   # yt-dlp 抓取社群影片原始檔
├── video_io.py     # ffmpeg 擷取影格／音訊
├── detector.py     # Grounding DINO 任意主體偵測
├── segmenter.py    # SAM 2.1 影片追蹤（提示紀錄＋重播機制）
├── matting.py      # 邊緣精修（guided filter、雜點清除）
├── exporter.py     # MP4 / WebM / GIF / PNG / APNG 輸出
├── render.py       # 預覽疊圖
└── ui.py           # Gradio 手機版介面
```

本機執行（需 NVIDIA GPU，CPU 也能跑但很慢）：

```bash
pip install torch torchvision
pip install -r requirements.txt
SAM2_BUILD_CUDA=0 pip install --no-deps "git+https://github.com/facebookresearch/sam2.git"
python app.py            # 加 --no-share 只在本機開啟、--password 設定密碼
python tests/smoke_test.py   # 端對端測試
```

## 授權與致謝
程式碼採 MIT 授權。使用了 [SAM 2](https://github.com/facebookresearch/sam2)（Apache-2.0）、
[Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-base)（Apache-2.0）、
[yt-dlp](https://github.com/yt-dlp/yt-dlp)、[Gradio](https://gradio.app)、FFmpeg。
請遵守各平台服務條款，只處理你擁有權利或已獲授權的影片。

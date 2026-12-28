# 🎬 影片自動去背工具 Video Background Remover

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/klwwwlk/video-bg-remover/blob/main/VideoBGRemover.ipynb)

貼上 Instagram／社群影片連結（或直接上傳影片），一鍵以 **`BiRefNet General`** 自動偵測主體（人物、手中物品、寵物、建築、商品…免選分類）並交給 **`SAM 2.1`** 雙向追蹤全片，輸出 **MP4、透明 WebM、GIF、PNG 序列、動態 PNG**。

單頁極速流程與行動裝置體驗參考整合了 [`Ultimate-AI-BG-remover`](https://github.com/klwwwlk/Ultimate-AI-BG-remover) 的設計。

## ✨ 主要特色

| 功能 | 說明 |
|---|---|
| 📱 單頁極速流程 | 取消分頁切換，一路往下滑完成；**手機版頂部固定即時預覽（`📌 已固定預覽`）**＋真實進度條與耗時明細 |
| 🔗 貼連結自動下載 | Instagram、Threads、Facebook、TikTok、YouTube、X…（`yt-dlp`，含 `socket_timeout`、輪播指定與 `cookies.txt`） |
| 🧠 萬用自動偵測 | 預設 **`BiRefNet General`**（人物＋手中物／寵物／建築一次全抓）；另附 **「僅保留人物」** 切換（沒偵測到人自動退回 BiRefNet） |
| 🎯 SAM 2.1 雙向追蹤 | 預設 **`base_plus`＋Colab T4 FP16 半精度**（比 FP32 快約 2 倍、省一半 VRAM），偵測完自動釋放偵測模型顯存 |
| 🔍 HTML5 縮放／平移／點選／筆刷 | 支援雙指捏合 `25%～800%`、`✋ 移動`、`🎯 點選`（智慧聯集／排除手中物品）、`🖌️ 筆刷`（直接塗抹新增／排除）、6 種遮罩色與復原／重設 |
| ⚠️ 可疑影格偵測 | 自動抓出主體消失或面積突變的影格，一鍵跳回畫布微調 |
| ✂️ 邊緣精修 | 3 段敏銳度預設（`20 / 50 / 85`）、羽化、內縮／外擴、**去白邊／去溢色（Color Decontamination）**、0.01s 預覽底色切換 |
| 💾 多種輸出 | MP4（綠／藍／白／黑／自訂色／模糊原背景／自訂圖片＋原音）、透明 WebM（VP9 alpha＋原音）、透明 GIF、PNG 序列 ZIP、APNG |
| 🌐 雙連線通道 | 支援 `gradio.live` 與 **Cloudflare Tunnel（`trycloudflare.com`）**，改善安卓 4G/5G 偶爾卡連線問題 |

## 🚀 使用方式（Colab）

1. 點上方 **Open in Colab**
2. **執行階段 → 變更執行階段類型 → T4 GPU**
3. 依序執行第 1 格（安裝與 GPU/ONNX 檢查）與第 2 格（可選 `Cloudflare Tunnel` 或「兩者同時開啟」）
4. 用安卓 Chrome 打開輸出的網址，一路往下滑：

```
① 貼連結／上傳 → ⚡ 載入並自動偵測主體
② 畫布上放大點選／筆刷微調（統一聯集遮罩） → ▶️ 追蹤全片
③ 檢查預覽與「⚠️ 可疑影格」→（有錯跳回去修再重新追蹤）
④ 調整邊緣精修／選擇格式 → 💾 產生並下載
```

### Instagram 需要登入怎麼辦？
IG 常擋未登入或雲端 IP 的請求。若下載失敗，可上傳自己的 `cookies.txt`（Netscape 格式）到「進階：cookies」，或先把影片存到手機再直接上傳。請只處理你有權使用的影片。

## 🧩 架構

```
vbr/
├── downloader.py   # yt-dlp 下載（含 timeout、輪播、cookies）
├── video_io.py     # ffmpeg 影格／音訊擷取（-ss/-t 精準裁切）
├── detector.py     # BiRefNet General + 僅人物優先（Grounding DINO）自動偵測
├── segmenter.py    # SAM 2.1 雙向追蹤（T4 FP16、單一聯集遮罩與點選聯集）
├── matting.py      # 敏銳度預設、Guided Filter、去白邊／去溢色
├── exporter.py     # MP4 / 透明 WebM / GIF / PNG ZIP / APNG 輸出（預計算靜態背景）
├── canvas.py       # HTML5 雙指縮放／平移／點選／筆刷畫布與手機固定預覽樣式
├── render.py       # 預覽疊圖
├── utils.py        # 共用工具（自動清暫存、硬體偵測、Gradio 4/5/6 相容）
└── ui.py           # 單頁垂直捲動 Gradio 介面與 Cloudflare Tunnel
```

本機執行：

```bash
pip install torch torchvision
pip install -r requirements.txt
SAM2_BUILD_CUDA=0 pip install --no-deps "git+https://github.com/facebookresearch/sam2.git"
python app.py --tunnel gradio      # 可選 cloudflare / both / --no-share / --password PW
```

## 授權與致謝
程式碼採 MIT 授權。整合使用了 [Ultimate-AI-BG-remover](https://github.com/klwwwlk/Ultimate-AI-BG-remover)、
[SAM 2](https://github.com/facebookresearch/sam2)、[BiRefNet / rembg](https://github.com/danielgatis/rembg)、
[Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-base)、
[yt-dlp](https://github.com/yt-dlp/yt-dlp)、[Gradio](https://gradio.app) 與 FFmpeg。

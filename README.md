# 🎬 精剪 AI Studio（CutPulse AI）

專為 **iPhone（免電腦）** 與 **100% 免費（不綁卡、不開付費）** 打造的台灣繁體中文 AI 自動剪輯工作台。

## 核心特色

1. **\$0 免費底線架構**：預設 100% 免費開源引擎（Google Colab 免費 T4 GPU ＋ `Faster-Whisper` ＋ `OpenCC` ＋ `FFmpeg` ＋ 免註冊 Cloudflare Tunnel），完全不需信用卡或付費 API；另保留選配「混合 Gemini 模式」（可使用 Google AI Studio 免費層 API Key，預設 `gemini-4-hydrogen`）。
2. **高精度「講錯會再講一遍 (NG Take)」引擎 v2**：
   - 半句卡詞重開自動刪前留後；連續重講 2～5 遍自動只留**最後一遍**。
   - 兩級口誤提示語：強提示支援**單句內精準切分**（「啊講錯了重來＋正確句」只刪前半、保留後半）；弱提示與模糊提示附帶反誤判護欄。
   - 保護列點（「第一個技巧…／第二個技巧…」）、常見起手式（「我覺得…」）與正常舉例（「再一次提醒大家」「如果你講錯了也沒關係」），不亂刪好內容。
3. **零截斷繁體中文 ASS 字幕與無漂移逐詞高亮**：
   - 台灣用語自動校對（視頻→影片、軟件→軟體、項目→專案等）＋自訂專有名詞詞庫。
   - 長句自動依標點分時拆成多組雙行字幕（絕不截斷），`shorts_pop` 使用精準輸出時間軸逐詞琥珀金高亮。
   - 完整支援 **iPhone HDR (HLG / Dolby Vision) → SDR 自動色調映射**。
4. **精準音訊與人聲閃避**：
   - 呼吸留白絕不侵入已刪除 NG／贅詞禁區，也不與相鄰保留片段重疊；連續片段自動合併避免句中微淡出塌陷。
   - 支援真實詞級贅詞切音訊，以及依 `ducking_db` 滑桿精準控制的人聲自動閃避（Audio Ducking）。
5. **針對 Colab + iPhone 全面強化**：
   - **8 MB 分塊上傳**突破 Cloudflare Tunnel 100 MB 上限，並自動背景產生 SDR 輕量預覽代理檔。
   - **非同步背景作業輪詢**突破 Tunnel ~100 秒逾時限制，長影片分析與匯出不中斷。
   - **60 fps `requestAnimationFrame` 即時跳段預覽**（解決 iOS Safari `timeupdate` 延遲）＋ **HTTP Range 206** 流暢拖拉。
   - **預編譯 PWA (`frontend/dist`)**：Colab 免裝 Node.js 即開即用。

---

## 📱 iPhone 免電腦一鍵啟動（Google Colab 免費 T4 GPU）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ian0988815495-ctrl/cutpulse-ai/blob/main/colab/CutPulse_AI_Colab_GPU.ipynb)

1. 直接點上方 **Open in Colab** 連結（或請 Muse 開啟 `https://colab.research.google.com/github/ian0988815495-ctrl/cutpulse-ai/blob/main/colab/CutPulse_AI_Colab_GPU.ipynb`）。
2. 上方選單切換執行階段為免費 **`T4 GPU`**，按 **「全部執行」**。
3. 約 1～2 分鐘後系統會自動完成 **DNS（1.1.1.1 / 8.8.8.8）＋ HTTPS `/api/health` 200 ＋ 前端首頁驗證**，並同時提供兩種免費入口：
   - **公開 HTTPS 網址（跨裝置／Muse 代開推薦）**：預設採免註冊 OpenSSH 通道 `Pinggy`（TCP 443 不限速，首次點一下 Enter Site 即進剪輯台），異常時自動容錯切換至 `localhost.run`，內建每 25 秒心跳監控與斷線自動重連。
   - **Colab 官方安全視窗（同瀏覽器最穩）**：使用 Google Colab 官方 `serve_kernel_port_as_window`，完全不經過任何外部代理通道。
4. 用 iPhone Safari 點開即可全螢幕匯入相簿影片、剪輯並下載 MP4 存回相簿！（建議點分享 → **加入主畫面**）

---

## 💻 本機開發／驗證指令

```bash
# 1. 安裝後端套件
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
# 選配 GPU / Whisper / Librosa：
# pip install -r backend/requirements-gpu.txt

# 2. 執行完整端到端測試
.venv/bin/pytest -v tests/

# 3. 啟動統一服務（同時託管 API 與預編譯 PWA）
python3 backend/run_server.py
```

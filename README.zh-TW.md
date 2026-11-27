<div align="center">

<img src="assets/icon.svg" width="84" alt="MotionLock">

# MotionLock（繁體中文）

**用程式碼鎖死 Google Flow（`Omni 1.2`）與免費版 Grok 的走位、頓點與道具——秒數自由設定（4s–15s）、免付費 API 金鑰、純 MIT 授權。**

[English README](README.md) · [提示詞範本 (PROMPTS.md)](PROMPTS.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a?style=flat-square)](LICENSE)
[![Google Flow](https://img.shields.io/badge/Google_Flow-Omni_1.2-2563eb?style=flat-square)](#解決什麼痛點)
[![Grok 720p](https://img.shields.io/badge/Grok_720p-Free_Tier-111827?style=flat-square)](#解決什麼痛點)
[![Output](https://img.shields.io/badge/Previs-24fps_Muted_MP4-d97706?style=flat-square)](#快速開始)

<br>

<img src="assets/demo_triple.gif" width="460" alt="上：MotionLock 動作預演｜中：Google Flow Omni 1.2（18點）｜下：Grok 720p（免費）">

*上：MotionLock 靜音預演（瀏覽器免費微調）｜中：Google Flow `Omni 1.2`（18 點）｜下：免費版 Grok 720p（順手治好掉劍毛病）。*

</div>

---

## 解決什麼痛點？

單靠「起手圖＋文字提示詞」反覆重跑生武打或動作影片時，兩大主力模型各有死穴：
- **免費版 Grok 720p**：動能跟 3D 畫風鎖得很狠，**但砍到一半武器常人間蒸發，且秒數容易縮水**（例如選 10 秒變 8 秒）。
- **Google Flow（`Omni 1.2`）**：多鏡快剪道具穩，**但長鏡頭容易動作偏飄，切特寫常往寫實古裝劇漂移**。

透過 **MotionLock** 在瀏覽器用 HTML5 Canvas 先把走位、受擊頓點、騰空拋物線與換位寫死（零點數反覆預覽微調），再輸出靜音 24fps 參考影片連同起手原圖餵給 **Google Flow（網頁版素材模式）** 或 **Grok（免費版）**：

1. **改走位零點數成本**：瀏覽器開 `previs.html` 直接拖拉預覽，頂部 `CONFIG` 自由調整秒數（4s–15s）、跳躍高度與 3 格受擊頓點。
2. **Google Flow（`Omni 1.2` 6 秒範例只花 18 點）**：3D CG 畫風不漂移，拼刀、騰空下劈、左右換位站定幾乎照表操課。
3. **免費版 Grok 720p（$0）**：連 360° 倒立空翻都照演，乖乖給足指定秒數，而且**順手治好女主長劍消失的毛病**。

## 不用手寫 JS：怎麼改招式與換場景？

`render_previs.py` 只負責把 HTML 畫面算成靜音 MP4，你完全不需要自己手刻 300 行 Canvas 動畫：

- **微調節奏（免改程式碼）**：瀏覽器打開 `previs.html`，直接用畫面下方的參數列即時調整 `Duration`（秒數）、`Clash 1/2`、`Hit-Stop` 頓幀與 `Aerial Height` 跳躍高度，調好按 **Copy CLI Command** 一鍵複製算圖指令。
- **大改招式或換全新劇情（交給 AI 寫程式）**：直接用人話跟 **Antigravity、Claude Code、Codex 或 Cursor** 講（下面這段可直接複製改詞）：

  > 幫我修改 `previs.html`（保留 `window.PREVIS_META` 與 `window.renderFrame(frameIdx)` 接口，在 `?headless=1` 模式下禁止畫地面網格、火柴人細線或血條 HUD）：改成 8 秒 24fps；第 2 秒紅衣角色改掃堂腿、青衣角色騰空後翻閃過；第 4.5 秒兩人在空中拼刀硬停 4 格；最後鏡頭慢拉遠收尾。改完直接幫我跑 `python3 render_previs.py render previs.html`。

在瀏覽器裡免費反覆微調到完全滿意，最後才進 Flow 或 Grok 生片一次過。

## 快速開始

```bash
# 1. 瀏覽器開 previs.html 確認動作無誤（或叫 Coding Agent 照上面範本改完）
# 2. 算圖產出靜音 24fps 動作預演 + 12 格體檢圖
pip install playwright
python3 render_previs.py render previs.html -o out/previs_mute.mp4 --sheet out/previs_check_12.jpg

# 3. 拿到 Flow / Grok 成片後，一鍵壓出統一 24fps 三層同步對比片
python3 render_previs.py compare \
  out/previs_mute.mp4 flow_output.mp4 grok_output.mp4 \
  -l "1. MotionLock Previs (Muted)" \
  -l "2. Google Flow Omni 1.2 (18cr | Audio)" \
  -l "3. Grok 720p (Free Tier)" \
  --audio-from 1 \
  -o out/triple_compare.mp4
```

詳細上傳步驟與實測提示詞見 [PROMPTS.md](PROMPTS.md)。

## 授權

[MIT](LICENSE)

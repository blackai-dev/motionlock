<div align="center">

<img src="assets/icon.svg" width="84" alt="MotionLock">

# MotionLock（繁體中文）

**用程式碼與真實 3D 骨架鎖死 Google Flow（`Omni 1.2 Flash`）與免費版 Grok 的動作、道具與 360° 繞鏡——免付費 API 金鑰、純 MIT 授權。**

[English README](README.md) · [提示詞範本 (PROMPTS.md)](PROMPTS.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a?style=flat-square)](LICENSE)
[![v0.2 3D SMPL](https://img.shields.io/badge/v0.2-3D_SMPL_+_Blender_360°-dc2626?style=flat-square)](#v02固定機位實拍--3d-smpl-白模--360-繞鏡)
[![Google Flow](https://img.shields.io/badge/Google_Flow-Omni_1.2-2563eb?style=flat-square)](#flow-omni-vs-免費-grok-實測對照)
[![Grok 720p](https://img.shields.io/badge/Grok_720p-Free_Tier-111827?style=flat-square)](#flow-omni-vs-免費-grok-實測對照)

<br>

<img src="assets/ep11_cover_5x2.jpg" width="760" alt="左：Blender 3D SMPL 白模｜中：世界 A 晨霧竹林｜右：世界 B 月夜煙雨古寺">

*v0.2：一支最普通的固定機位實拍武術片 → 免費 Colab 抽 3D SMPL 骨架 → Blender Cycles 重架 360° 低仰拍繞鏡 → 零重拍一次生出「晨霧竹林」與「月夜煙雨古寺」雙世界成片（Google Flow Omni 各花 15 點）。*

</div>

---

## v0.2：固定機位實拍 → 3D SMPL 白模 → 360° 繞鏡

網路上不少「白模轉武俠」短片其實是用 2D 成片反洗成灰白假人，鏡頭完全鎖死在原片機位上。

**MotionLock v0.2（`smpl_3d/`）** 走的是真 3D 路線：拿任何一支固定機位實拍影片，在免費 Colab GPU 抽出真實人體 3D 骨架（`SMPL`），拉進 Blender Cycles 綁上銀鋼直劍，自己架出一條原片根本不存在的 **330°–360° 低仰拍繞鏡**：

<div align="center">
<img src="assets/ep11_dual_world.gif" width="340" alt="上：Blender 3D SMPL 360° 繞拍｜下：同骨架一鍵換裝晨霧竹林＋月夜煙雨古寺">
</div>

### 三步驟跑完整條 3D 流程

1. **先抓黑屏再切片**（避免轉場黑畫面讓 SMPL 瞬間崩塌）：
   ```bash
   ffmpeg -i source.mp4 -vf "blackdetect=d=0.05:pix_th=0.10" -an -f null -
   ffmpeg -ss 3.95 -to 9.20 -i source.mp4 -c:v libx264 -crf 18 -an input_clip.mp4
   ```
2. **Colab GPU 抽 3D SMPL 骨架**（NeurIPS 2024 NLF TorchScript，免裝複雜套件、自動平順＋貼地 `Z=0`）：
   ```bash
   INPUT_VIDEO=/content/input_clip.mp4 OUT_NPZ=/content/smpl_motion.npz \
     python3 smpl_3d/colab_extract_nlf_smpl.py
   ```
3. **Blender 4.2 Cycles 算出 360° 低仰拍白模母片**：
   ```bash
   SMPL_NPZ=/content/smpl_motion.npz OUT_DIR=/content/frames_hd \
     blender -b --python smpl_3d/blender_smpl_fpv.py

   ffmpeg -y -framerate 24 -i /content/frames_hd/frame_%04d.png \
     -c:v libx264 -crf 17 -pix_fmt yuv420p -an smpl_360_fpv_mute.mp4
   ```

### Flow Omni vs. 免費 Grok 實測對照（同 3D 白模＋同角色參考圖＋同 Prompt）

| 平台 / 成本 | 360° 運鏡鎖定 | 動作與持劍貼合 | 畫質與臉部還原 | 原片音量 | 適用情境 |
|---|---|---|---|---|---|
| **Google Flow `Omni 1.2 Flash`**（`15 點`） | **乖乖繞完 360°**（含前景紅柱視差） | **起手與收尾大弓步 1:1 鎖死** | 電影感乾淨（約 5–6 Mbps，快動作略軟） | 偏小聲（`-33`～`-40 dB`，建議後製拉響度＋補鼓聲） | **真 3D 運鏡控制、同骨架一鍵換多世界** |
| **Grok Fast**（`$0 免費`） | 鏡頭定死在正面，幾乎沒繞 | 中段開始自由發揮 | **超銳利 35mm 質感（約 15.5 Mbps）＋臉最貼參考圖** | 自帶大聲拔劍聲＋古風配樂（`-21`～`-26 dB`） | 不需 360° 繞鏡的正面角色動態海報 |

---

## v0.1：免 GPU 2D HTML5 Canvas 預演引擎（`previs.html` + `render_previs.py`）

如果你想零 GPU、零點數快速在瀏覽器微調雙人走位、受擊頓點、騰空下劈與左右換位，原本的 2D Canvas 預演流程一樣完整保留：

<div align="center">
<img src="assets/demo_triple.gif" width="440" alt="上：MotionLock 2D 動作預演｜中：Google Flow Omni 1.2（18點）｜下：Grok 720p（免費）">
</div>

```bash
pip install playwright
python3 render_previs.py render previs.html -o out/previs_mute.mp4 --sheet out/previs_check_12.jpg

# 一鍵壓出統一 24fps 同步對比片（自動處理幀率差異與 Grok 內嵌封面軌）
python3 render_previs.py compare \
  out/previs_mute.mp4 flow_output.mp4 grok_output.mp4 \
  -l "1. MotionLock Previs (Muted)" \
  -l "2. Google Flow Omni 1.2 (18cr | Audio)" \
  -l "3. Grok 720p (Free Tier)" \
  --audio-from 1 \
  -o out/triple_compare.mp4
```

實測提示詞（含 v0.2 晨霧竹林／月夜煙雨古寺雙世界 Prompt 與上傳步驟）請見 [PROMPTS.md](PROMPTS.md)。

## 授權

[MIT](LICENSE)

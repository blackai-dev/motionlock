<div align="center">

<img src="assets/icon.svg" width="84" alt="MotionLock">

# MotionLock（繁體中文）

**結合 2D/3D 動作白模定錨與 `>20–60s` 本地 FFmpeg 真尾幀長片引擎（CLI + Stdio MCP + Agent Skill），跨平台通吃 Google Flow（`Omni 1.2`）、Muse 與 Grok——Mac / Linux 純 MIT 授權。**

支援 macOS 和 Linux，不支援 Windows。

[English README](README.md) · [提示詞範本 (PROMPTS.md)](PROMPTS.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a?style=flat-square)](LICENSE)
[![v0.5 商業廣告全套工具包](https://img.shields.io/badge/v0.5-商業廣告全套工具包-ea580c?style=flat-square)](#v05商業廣告全套工具包導演-skill--720-綠幕幀庫--防-ppt-動效片尾)
[![v0.4 21s+ 尾幀長片 + MCP](https://img.shields.io/badge/v0.4-21s+_尾幀長片_+_MCP-7c3aed?style=flat-square)](#v04跨平台本地-ffmpeg-真尾幀長片引擎cli--mcp--skill2060s-無縫短片)
[![v0.3 GVHMR + FootLock](https://img.shields.io/badge/v0.3-GVHMR_+_FootLock-059669?style=flat-square)](#v03世界座標-gvhmr--地面校正--腳部鎖定mac--linux--免費-colab)
[![v0.2 3D SMPL](https://img.shields.io/badge/v0.2-3D_SMPL_+_Blender_360°-dc2626?style=flat-square)](#v02固定機位實拍--3d-smpl-白模--360-繞鏡)
[![Google Flow](https://img.shields.io/badge/Google_Flow-Omni_1.2-2563eb?style=flat-square)](#flow-omni-vs-免費-grok-實測對照)

<br>

<img src="assets/v04_dual_21s_chain.jpg" width="760" alt="上：Google Flow Omni 1.2 21.25 秒暴雪血楓冰封千劍｜下：Muse 20.9 秒暗夜火山萬劍歸宗">

*v0.4：先用 v0.3 GVHMR + FootLock 3D 白模把第 1 幕（`0–5.3s`）物理定錨，再用本地 `ffmpeg` 尾幀接續＋接縫 RGB MAE 檢驗與 Contact Sheet 驗片，在 **Google Flow** 與 **Muse** 上實測串出 `>21 秒` 連貫短片（Mac / Linux 純 MIT）。*

</div>

---

## v0.5：商業廣告全套工具包（導演 Skill + 720° 綠幕幀庫 + 防 PPT 動效片尾）

**MotionLock v0.5** 把流程從武俠長片正式擴展到商業廣告與產品展示全棧工作流（`tools/` + `skills/director-prompt-core/`）：

- **雙路線製作分工＋導演防坑 Skill（`skills/director-prompt-core/SKILL.md`）**：
  - **大動作／體育／武打** → MotionLock v0.3/v0.4 **3D GVHMR 白模＋尾幀長片串接**。
  - **360°/720° 產品秀／換裝變色** → **純綠幕（`#00B140`）720° 繞鏡透明幀庫**＋程式動效合成。
  - 內建分鏡幾何表、直白物理動作指令、合規預檢，以及繞鏡專屬避坑庫（`references/direction-traps.json`：禁寫負面詞「不要轉盤」避免招出黑圓盤切鞋底，改正向 `Bullet-time 720° orbital camera`＋鞋底留 `>=12%` 純綠邊距；鎖死視線朝鼻尖正前方防止「蒙娜麗莎斜眼追鏡頭」）。
- **純綠幕（`#00B140`）720° 幀庫＋180° 高速無縫換裝（`tools/greenscreen_framebank.py`）**：
  - 採綠通道超量法（`G - max(R, B)`）＋保亮溢綠消除，同步保住細髮絲、純白衣領與**淺黃色系**（`#F6E27F`），背景精準清零。
  - 將繞鏡影片轉成每 `1°` 一張透明 PNG 幀庫（`deg_000..719.png`＋`manifest.json`），支援眨眼幀補幀；內建 `swap-compose` 把換裝點精準藏在 **180° 純背面角速度峰值＋快門動態模糊幀**。
- **防 PPT 動態字卡與色卡掃入合成器（`tools/motion_title_card.py`）**：
  - 無頭 Chromium HTML5 Canvas 2D 透明算圖＋FFmpeg 零音畫飄移合成（`-c:a copy`，不搶桌面焦點）。
  - 支援 `mask-reveal`（`#005` + `#022`）、`impact-slam`（`#024` + `#022`）、`lower-third` 與全新 `swatch-sweep`（鋸齒邊布料色卡採 **快進場 → 緩漂自轉永不歸零 → S 型加速甩出**＋動態模糊殘影）；既有片尾字卡亦預設開啟停留期微漂移（可用 `--no-alive-drift` 關閉）。

### 快速上手（v0.5）

```bash
# 1. 跑綠幕精摳自測（驗證細髮絲／純白／淺黃／鞋底保留度）
python3 tools/greenscreen_framebank.py self-test --outdir out/gs_qa

# 2. 從 #00B140 繞鏡片抽出 720° 每 1° 透明 RGBA 幀庫
python3 tools/greenscreen_framebank.py extract \
  --input orbital_green.mp4 --outdir out/bank_01 --degrees 720

# 3. 合成商業撞擊片尾或三張布料色卡掃入
python3 tools/motion_title_card.py \
  --input ad_master.mp4 --output ad_final.mp4 \
  --preset impact-slam --headline "It's ME!" --subline "OWN THE NIGHT" --position top

# 4. 跑 v0.5 單元與 FFmpeg 整合測試
python3 -m pytest -v tools/test_showcase_kit.py
```

### 致謝與授權出處（v0.5）
- 導演分鏡規則與避坑詞庫精簡自 [Emily2040/seedance-2.0](https://github.com/Emily2040/seedance-2.0)（MIT 授權，見 `skills/director-prompt-core/references/LICENSE`）。
- 片尾字卡與掃光緩動曲線（`#005`、`#022`、`#024`）移植自 [showheyohtaki/motion-prompt](https://github.com/showheyohtaki/motion-prompt)（MIT 授權）。
- 720° 純綠幕幀庫、禁負面詞轉盤、防斜眼視線鎖定、180° 背面高速無縫換裝與中段永不歸零緩漂色卡曲線，靈感來自 [@XinWEN2001](https://x.com/XinWEN2001/status/2128344668639490190) 的公開工作流拆解。

---

## v0.4：跨平台本地 FFmpeg 真尾幀長片引擎（CLI + MCP + Skill，20–60s 連貫短片）

直接用文字請 AI「續長影片」很容易在切點變天或主角換臉。**MotionLock v0.4（`chain/`）** 把可控的工程環節——「**v0.3 3D 白模起手定錨**」、「**本地 `ffmpeg` 尾幀抽取**」、「**接縫誤差檢驗**」與「**指紋斷點續跑**」——打包成跨 **macOS / Linux** 的 CLI 與 MCP 引擎：

- **雙後端通吃**：
  - `--backend gflow`：串接官方 `gflow` CLI（第 1 幕 `video edit` 吃白模 MP4 → 後續幕 `video i2v --initial-frame` / `--end-frame`），Linux 下自動包 `xvfb-run` 不跳前景搶焦點。
  - `--backend muse`：直連使用者自己已登入的 Chrome CDP 分頁（`https://muse.ai/`），**不用裝 Windows 限定 Electron App、零帳密儲存**。
- **交易級安全與接縫驗證**：
  - **持久化總預算帳本（`budget_ledger.json`）**：送出前預扣該幕上限，逾時／未知錯誤保留預扣額度，跨重試絕不超支 `max_total_credits`；帳本損毀時**拒絕執行**（不會當成 0 重算），並以 out_dir 鎖防止併發重複扣額度。
  - **安全快取與舊片保護**：先寫 `<act_id>.tmp.mp4` 並用 `ffprobe` 驗證，替換影片前移除舊指紋，再寫入包含 `scene_geometry` 與 `hero_ref_png` 等輸入的新指紋。若這段期間中斷，無指紋的 MP4 需明傳 `--force` 重算，或 `--adopt-legacy` 直接採用。採用不會驗證影片輸入；舊版已造成的影片與指紋錯配也無法自動檢出。
  - **全幕預檢＋連鎖 `dry-run`**：阻擋路徑穿越、起跑前驗證所有幕的類型／秒數／檔案，修改前幕時 `dry-run` 自動推算後續連鎖重算額度；正式執行前會先對**所有幕**跑同一套零花費預檢（舊片保護、連鎖、最壞預算、`initial_frame`），第一次付費呼叫前就擋下。
  - **逐幕接縫門檻＋原音畫時間戳保留**：每幕跑完立刻算接縫 RGB MAE（gflow 預設**開啟**停機門檻，可用 `--no-fail-on-seam-warning` 關閉；只檢查尾幀接續的幕，刻意換場的 whitebox／`initial_frame` 幕不算接縫），剪接同時保留原始音畫起點時間差與等長微淡入淡出（5 幕實測 `av_drift = 0.000s`），並支援全域 `scene_geometry` 空間鎖與 `end_frame` 落地回鎖。
- **一包三吃**：
  1. **CLI**：`python3 -m chain.cli {probe,last-frame,sheet,stitch,run,mcp-config}`
  2. **零相依 Stdio MCP Server**：`python3 -m chain.mcp_server`（純 Python 3.10+ 標準庫 JSON-RPC 2.0，支援 Antigravity / Claude Code / Cursor）
  3. **Agent Skill**：[skills/motionlock-chain/SKILL.md](skills/motionlock-chain/SKILL.md)

### v0.4 實測踩坑與內建解法
1. **Flow MP4 音軌略長於視訊**：傳統 `ffmpeg -sseof -0.08` 常落空抽不到最後一幀；`chain/ffmpeg_utils.py` 改用尾段反轉取第 0 幀（`-sseof -0.6 -an -vf reverse -frames:v 1`）穩定命中。
2. **飛天落地場景穿幫**：高空畫面往下接若只鎖起點，模型容易自己多畫出涼亭或石燈籠；在最終幕 manifest 加上 `"end_frame"` 指回第 1 幕原場景畫面並重跑，斷點續跑會自動跳過前兩幕（0 重複扣點），把人物精準送回原場景收勢。
3. **參考圖觸發第三方內容保護**：提示詞避免寫電影名或導演名，改寫純原創角色描述即可避免誤判退點。
4. **Known Issue — 強方向性地形（橋樑／走廊）高空回落 90° 融變**：旋轉對稱場景（圓形祭壇、雪原）飛天落地極穩；但窄橋等具單一主軸的地形，一旦飛入純天空失去地標，降落時被 `end_frame` 硬拉容易中段發生 90° 橋向融解。建議在 manifest 頂層宣告 `"scene_geometry"` 鎖死鏡頭與主軸夾角（例如全程左右橫向平行鏡頭），並務必肉眼／VLM 檢查每幕 Contact Sheet。

### 快速上手（v0.4）

```bash
# 直接照劇本 manifest.json 跑完 3 幕 >21 秒（支援 --dry-run 與自動斷點續跑）
python3 -m chain.cli run --manifest story.json --backend gflow --out-dir out/story

# 印出可直接貼進 Claude Code / Cursor / Antigravity 的 MCP 設定 JSON
python3 -m chain.cli mcp-config

# 跑完整單元測試（含預算帳本、逾時殘檔、快取中斷、FFmpeg、CLI 與真實 stdio MCP 協定測試）
# （建議在虛擬環境中執行，若尚未安裝 pytest 先安裝）
python3 -m pip install pytest
python3 -m pytest -v chain/
```

---

## v0.3：世界座標 GVHMR + 地面校正 + 腳部鎖定（Mac / Linux / 免費 Colab）

v0.2 的單幀相機空間模型（NLF）在快速轉身時容易腳底滑步、跳躍被壓扁貼地、手腕角度飄移。**MotionLock v0.3** 以 **100% 純 NumPy / MIT 程式碼** 串接 [zju3dv/GVHMR](https://github.com/zju3dv/GVHMR)（SIGGRAPH Asia 2024），不用綁 Windows、也不用從原始碼編譯 `pytorch3d`，直接在免費 Colab GPU 上跑完世界座標動捕＋地面俯角拉平＋保跳躍腳部鎖定：

<div align="center">
<img src="assets/ep12_nlf_vs_gvhmr.jpg" width="760" alt="上排：NLF vs GVHMR+FootLock 白模｜下排：同組 Flow Omni 1.2 Flash 竹林成片">
</div>

### 同段五秒實拍武術片實測對照（同白模運鏡、同參考圖、同 Flow Prompt）

| 指標 | v0.2 NLF（舊版） | v0.3 GVHMR + FootLock（新版） | 改善 |
|---|---|---|---|
| 支撐腳橫向滑步（中位數） | `0.804 m/s` | `0.366 m/s` | **-54.5%** |
| 骨盆加速度抖動（mean / p95） | `13.59 / 33.75 m/s²` | `4.75 / 10.31 m/s²` | **-65.0% / -69.5%** |
| 全身 24 關節時序抖動 | `22.06 m/s²` | `14.49 m/s²` | **-34.3%** |
| 真實抬腳／起跳高度 | `0.000 m`（逐幀壓扁） | `0.108 m`（保留真實離地） | 自動校正 `4.33°` 鏡頭俯角地板 |
| 劍路與收尾大弓步貼合 | 中段劍刃穿頭、收尾歪成馬步 | 零穿頭穿胸、低身弓步俐落定格 | 直接反映在 Flow 成片 |

### 新增模組（`smpl_3d/`，純 MIT）
- `smpl_3d/colab_extract_gvhmr.py` — 免費 Colab T4/L4 一鍵跑 GVHMR（內建純 PyTorch `pytorch3d.transforms` shim，免編譯），直接輸出 Blender 專用 `smpl_motion_gvhmr.npz`。
- `smpl_3d/import_rgbmocap_gvhmr.py` — 將 GVHMR（`hmr4d_results.pt`）、FlowHMR 或 RGB MoCap 匯出的 `63/69` 維 SMPL/SMPL-X 姿勢直轉 MotionLock Blender Z-up 格式（`--coord gvhmr`）。
- `smpl_3d/foot_contact_lock.py` — 自動 IRLS 地面俯角校正＋支撐腳 XY 鎖定（同時保留真實騰空跳躍）。

### 一鍵免費 Colab + Antigravity CLI（`agy`）白模工廠

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blackai-dev/motionlock/blob/main/colab/MotionLock_Whitebox_Agy.ipynb)

Google Colab（包含免費 T4 方案）現在直接在與 GPU kernel 同一台容器內建 **Antigravity CLI（`agy`）**，免本地 GPU、免折騰 Blender 環境就能產出 3D 白模：
1. 點上方 **Open In Colab** 開啟 `colab/MotionLock_Whitebox_Agy.ipynb`，並切到 **Runtime → Change runtime type → T4 GPU**。
2. 執行 **Cell 1**：掛載 Google Drive、拉下本 repo，並自動安裝 [`skills/motionlock-colab-whitebox/SKILL.md`](skills/motionlock-colab-whitebox/SKILL.md) 到 `~/.gemini/config/skills/`（與 `~/.gemini/skills/`）。
3. 叫出 **Antigravity CLI**（`Ctrl+Shift+P` / `Cmd+Shift+P` → **Antigravity CLI**，或在 Colab Terminal 輸入 `agy`），下達 `/motionlock-colab-whitebox` 並指定 Google Drive 裡的來源影片與 `SMPLX_NEUTRAL.npz` —— `agy` 會自動處理黑屏裁切、GVHMR + FootLock 抽骨架、先抽 3 張關鍵幀 QA、跑無頭 Blender 4.2 Cycles GPU 算圖，最後把白模 MP4 與 3×2 Contact Sheet 存回 Drive。（Notebook 的 Cell 3 也保留了不透過 `agy` 的單格直跑版本。）

### 模型檔案說明（本專案不附帶 SMPL-X 權重）
依官方授權規範，本 Repo **不含**任何 `SMPL-X` 或 `SMPL` 模型檔：
1. 請至官方網站 [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de/) 免費註冊並下載 `SMPLX_NEUTRAL.npz`（GVHMR 訓練基準為中性模型 `NEUTRAL`）。
2. 將你的影片（`/content/input_clip.mp4`）與 `SMPLX_NEUTRAL.npz`（`/content/SMPLX_NEUTRAL.npz`，若用 Colab CLI 可切 25MB `smplx.part.*` 自動合併）上傳後執行：
   ```bash
   INPUT_VIDEO=/content/input_clip.mp4 SMPLX_NEUTRAL=/content/SMPLX_NEUTRAL.npz \
     OUT_NPZ=/content/smpl_motion_gvhmr.npz python3 smpl_3d/colab_extract_gvhmr.py
   ```
3. 也可單獨對既有 MotionLock `.npz` 套用腳部鎖定：
   ```bash
   python3 smpl_3d/foot_contact_lock.py input.npz output_locked.npz --fps 24
   ```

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

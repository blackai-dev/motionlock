<div align="center">

<img src="assets/icon.svg" width="76" alt="MotionLock">

# MotionLock（繁體中文）

**幫 AI 影片鎖住動作與鏡頭——從一支參考實拍片，做出 `>20 秒` 連貫短片或 720° 商業無縫換裝。**

*v0.7 · 支援 macOS / Linux（不支援 Windows）· 免費 Colab T4（`v5-free` 零 SMPL-X）· CLI + MCP + Agent Skills · MIT + Apache-2.0*

[English](README.md) · [Colab 一鍵開白模](https://colab.research.google.com/github/blackai-dev/motionlock/blob/main/colab/MotionLock_Whitebox_Agy.ipynb) · [技術架構與實測數據](docs/ARCHITECTURE_AND_BENCHMARKS.md) · [提示詞範本](PROMPTS.md)

[![Release: v0.7](https://img.shields.io/badge/Release-v0.7-2563eb?style=flat-square)](https://github.com/blackai-dev/motionlock/releases/tag/v0.7)
[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a?style=flat-square)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blackai-dev/motionlock/blob/main/colab/MotionLock_Whitebox_Agy.ipynb)
[![Tests](https://github.com/blackai-dev/motionlock/actions/workflows/tests.yml/badge.svg)](https://github.com/blackai-dev/motionlock/actions/workflows/tests.yml)

<br>

<table>
  <tr>
    <td align="center" width="46%">
      <img src="assets/ep11_dual_world.gif" width="320" alt="3D SMPL 白模一鍵換多世界與 360° 繞鏡"><br>
      <sub><b>1 支實拍片 → 3D 白模 → 360° 繞鏡任意換世界</b></sub>
    </td>
    <td align="center" width="54%">
      <img src="assets/v04_dual_21s_chain.jpg" width="420" alt="Google Flow 與 Muse 實測 21 秒以上無縫長片"><br>
      <sub><b>真尾幀接續 → Flow / Muse 串出 >21 秒不漂移長片</b></sub>
    </td>
  </tr>
</table>

</div>

---

## MotionLock 解決什麼問題？

AI 影片生成前 5 秒通常很驚豔，但只要超過一幕，就很容易**鏡頭飄掉、腳底滑步、角色換臉或場景變天**。

MotionLock 拆成 **3 條獨立工作流**——你需要哪一條就用哪一條，也可以直接接給 **Claude Code / Cursor / Antigravity** 讓 AI Agent 幫你全程操作：

| 你想做什麼？ | 用這裡的哪個工具 | 需要本地 GPU？ | 入口 |
|---|---|---:|---|
| **1. 實拍影片轉 3D 動作白模**（餵給 Flow / Muse 轉繪） | 免費 Colab T4（**v0.7 `v5-free`**：零 SMPL-X · RTMPose + MediaPipe + ANNY + Blender 4.2） | **不用** | [看工作流 1](#1-實拍影片--3d-動作白模免費-colab--v07-v5-free) |
| **2. 把短片接成 `>20 秒` 連貫長片**（真尾幀＋預算防爆） | `chain` CLI + Stdio MCP（`gflow` / `muse`） | **不用** | [看工作流 2](#2-多幕串接成-20-秒連貫長片cli--mcp) |
| **3. 720° 綠幕換裝＋防 PPT 動態片尾字卡**（商業展示） | `tools/` + `director-prompt-core` Skill | **不用** | [看工作流 3](#3-720-綠幕換裝與動態片尾字卡) |

---

## 30 秒本地體驗（免 GPU、不花任何點數）

```bash
git clone https://github.com/blackai-dev/motionlock.git
cd motionlock
pip install -r requirements.txt   # 只要 numpy + pillow（系統需有 ffmpeg）

# 1. 試跑一份 3 幕 22 秒劇本預檢（0 花費，直接看分幕與預算規劃）
python3 -m chain.cli run --manifest examples/story.minimal.json --out-dir out/demo --dry-run

# 2. 試跑綠幕精摳自測（驗證髮絲／純白／淺黃／鞋底保留度）
python3 tools/greenscreen_framebank.py self-test --outdir out/gs_qa
```

---

## 最省事的用法：直接交給 AI Agent 幫你跑（推薦）

你不需要背任何 CLI 參數。只要掛上零相依 **Stdio MCP Server**、裝好對應 Skill，用自然語言下指令就好：

```bash
# 印出可直接貼進 Claude Code / Cursor / Antigravity 的 MCP 設定 JSON
python3 -m chain.cli mcp-config
```

內建 4 套 Agent Skills（`skills/`）：
- [`skills/motionlock-colab-whitebox/`](skills/motionlock-colab-whitebox/SKILL.md) — 在 Colab 內用 `agy` 一條龍出 **v0.7（`v5-free`）** 零 SMPL-X 3D 白模。
- [`skills/motionlock-chain/`](skills/motionlock-chain/SKILL.md) — 多幕 `>20s` 尾幀串接、接縫驗片與無縫剪輯。
- [`skills/director-prompt-core/`](skills/director-prompt-core/SKILL.md) — 分鏡幾何表、繞鏡避坑詞庫與合規預檢。
- [`skills/acestep-colab-bgm/`](skills/acestep-colab-bgm/SKILL.md) — 免費 Colab T4 跑 ACE-Step 1.5（MIT）生成指定 BPM／秒數配樂並無損 `-14 LUFS` 混音上片。

---

## 1. 實拍影片 → 3D 動作白模（免費 Colab · v0.7 `v5-free`）

在**免費 Google Colab T4** 上直接跑完全身＋42 點雙手 3D 動捕與無頭 Blender 4.2 Cycles 360° 繞拍白模——**全程零 SMPL-X、零 GVHMR、免註冊 MPI 帳號**。

1. 點擊開啟：[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blackai-dev/motionlock/blob/main/colab/MotionLock_Whitebox_Agy.ipynb)，並切到 **執行階段 → T4 GPU**。
2. 只要把你的參考影片放進 Google Drive（**不需要**註冊或上傳 `SMPLX_NEUTRAL.npz`）。
3. 執行 **Cell 1** 掛載 Drive 並裝好 Skill，接著可用 Colab 內建的 **Antigravity CLI（`agy`）** 下 `/motionlock-colab-whitebox`，或直接跑 **Cell 3**（`smpl_3d/colab_whitebox_v5_free.py` ＋ `smpl_3d/blender_studio_anny.py`）。

> 內建 T4 防踩雷：算完骨架會**立刻先備份 `motionlock_v5_free_anny.npz`、`v5_free_qa_summary.json` 與 `diag_v5_free_overlay.png` 進 Drive** 才啟動 Blender（也支援 `RENDER_ONLY_NPZ` 斷點續渲）；內建閉式公制 PnP 相機俯角與地板水平校正防懸空穿地，Blender 預設開啟 OptiX/CUDA GPU 去噪（`FAST_T4=1`）。

- **v0.7 預設引擎（`smpl_3d/colab_whitebox_v5_free.py` — 100% 可商用免註冊 MIT + Apache-2.0）**：
  - 全鏈條程式碼與模型權重皆為 **Apache-2.0 + MIT**（`RTMPose-WholeBody` 133 點 ＋ `MediaPipe Pose Landmarker Heavy` 3D 骨架先驗 ＋ 閉式公制 PnP 相機俯角水平校正 ＋ 原生 **NAVER ANNY v0.6** 104 骨骼與 42 點雙手直接聯合優化 ＋ `smpl_3d/blender_studio_anny.py`，內建 `--preset idol_slim | fitted | athletic_female | athletic_male | stylized_teen`）。開箱即可合法用於商業製作。
- **選配舊版與研究對照管線（`colab_extract_gvhmr.py`、`colab_whitebox_v4_anny.py`、`colab_convert_anny.py`）**：
  - 保留供學術對照或將既有的 SMPL-X `.npz` 轉成 **NAVER ANNY v0.6（13,718 頂點）**（需自行準備 MPI `SMPLX_NEUTRAL.npz` 與 GVHMR 權重；v4 數學規格見 [`docs/WHITEBOX_V4_MATH.md`](docs/WHITEBOX_V4_MATH.md)）。

---

## 2. 多幕串接成 `>20 秒` 連貫長片（CLI + MCP）

用本地 `ffmpeg` 尾段反轉抓像素精準尾幀（避開 Flow 音軌長於視訊的坑）、每幕跑完自動算接縫 RGB MAE 停機防爆、持久化總預算帳本防超支，支援指紋斷點續跑。

```bash
# 複製最小 3 幕範本修改
cp examples/story.minimal.json my_story.json

# 先跑 0 花費預檢（驗證路徑、秒數、連鎖重算與預算上限）
python3 -m chain.cli run --manifest my_story.json --out-dir out/my_story --dry-run

# 正式執行：支援 Google Flow（gflow CLI）或本地已登入的 Muse Chrome CDP（--backend muse）
python3 -m chain.cli run --manifest my_story.json --backend gflow --out-dir out/my_story
```

也可以單獨把本地 FFmpeg 小工具拿來用（完全免費）：
```bash
python3 -m chain.cli last-frame seg1.mp4 seg1_last.png
python3 -m chain.cli sheet seg1.mp4 seg1_sheet.png --cols 3 --rows 2
python3 -m chain.cli stitch seg1.mp4 seg2.mp4 seg3.mp4 -o final_21s.mp4
```

---

## 3. 720° 綠幕換裝與動態片尾字卡

專為商業產品秀與換裝廣告設計（`tools/`）：
- **純綠幕（`#00B140`）720° 透明幀庫**：綠通道超量法＋保亮溢綠消除，同步保住細髮絲、純白衣領與淺黃色系；換裝點精準藏在 **180° 純背面角速度峰值幀**。
- **防 PPT 動態字卡與布料色卡掃入**：無頭 Chromium HTML5 Canvas 2D 透明算圖＋FFmpeg 零音畫飄移合成（`-c:a copy`）。

```bash
# 從 #00B140 繞鏡片抽出每 1° 透明 RGBA 幀庫
python3 tools/greenscreen_framebank.py extract \
  --input orbital_green.mp4 --outdir out/bank_01 --degrees 720

# 合成動態片尾字卡（需先安裝：pip install playwright && playwright install chromium）
python3 tools/motion_title_card.py \
  --input ad_master.mp4 --output ad_final.mp4 \
  --preset impact-slam --headline "It's ME!" --subline "OWN THE NIGHT" --position top
```

---

## 深入技術細節、實測對照與舊版工具

完整工程說明、實測數據與早期流程都整理在 [`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md)：
- **v0.3 GVHMR + FootLock vs. NLF 實測對照**（腳底滑步 `-54.5%`、骨盆抖動 `-65.0%`、保留真實起跳高度）
- **Google Flow Omni 1.2 vs. 免費 Grok 實測對照**與完整提示詞（[`PROMPTS.md`](PROMPTS.md)）
- **v0.4 踩坑解法與安全保證**（`budget_ledger.json`、原子快取、`scene_geometry` 與 `end_frame` 鎖定）
- **v0.1 免 GPU 2D Canvas 預演**（`previs.html` + `render_previs.py`）與 **v0.2 NLF TorchScript**

### 執行測試

```bash
pip install pytest
python3 -m pytest -v chain/ smpl_3d/ tools/test_showcase_kit.py
```

---

## 致謝與授權

- 導演分鏡規則與避坑詞庫精簡自 [Emily2040/seedance-2.0](https://github.com/Emily2040/seedance-2.0)（MIT，見 [`skills/director-prompt-core/references/LICENSE`](skills/director-prompt-core/references/LICENSE)）。
- 片尾字卡與掃光緩動曲線（`#005`、`#022`、`#024`）移植自 [showheyohtaki/motion-prompt](https://github.com/showheyohtaki/motion-prompt)（MIT）。
- 720° 綠幕幀庫、180° 背面高速換裝與中段永不歸零緩漂色卡曲線靈感來自 [@XinWEN2001](https://x.com/XinWEN2001/status/2128344668639490190)。
- v0.7 預設 `v5-free` 3D 白模執行期串接 [Tau-J/rtmlib](https://github.com/Tau-J/rtmlib) / OpenMMLab RTMPose-WholeBody（Apache-2.0）、Google [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)（Apache-2.0）與 [naver/anny](https://github.com/naver/anny) 104 骨骼原生網格（Apache-2.0）；選配舊版研究對照流程串接 [zju3dv/GVHMR](https://github.com/zju3dv/GVHMR)。
- Colab 免授權費 AI 配樂執行期串接 [ACE-Music/ACE-Step-1.5](https://github.com/ACE-Music/ACE-Step-1.5)（MIT）。

### 授權邊界說明（License Boundary）
- **本專案程式碼與 Skills**：[MIT License](LICENSE)（`blender_*.py` 為透過 `blender --background --python` CLI 外部呼叫之獨立 MIT 腳本，本專案不散佈任何 Blender/GPL 二進位檔或衍生碼）。
- **100% 可商用預設管線（`smpl_3d/colab_whitebox_v5_free.py`）**：執行期套件、預訓練權重與匯出 `.npz` 網格全數為 **MIT 或 Apache-2.0**（`NAVER Corp. ANNY` 原生 `topology="anny"` Apache-2.0、`OpenMMLab / rtmlib RTMPose-WholeBody` Apache-2.0、`Google MediaPipe Pose Landmarker` Apache-2.0，**全程零接觸任何 SMPL-X、MANO 或 GVHMR 權重**）。
- **選配研究對照管線（`colab_extract_gvhmr.py` 與 `colab_whitebox_v4_anny.py`）**：本專案絕不打包任何第三方權重。若使用者自行選用上述研究腳本並載入自備之 MPI `SMPLX_*.npz` 與 `zju3dv/GVHMR` 權重，該執行流程仍受上游非商用研究授權條款約束（商業用途請改用預設 `colab_whitebox_v5_free.py` 或自行取得上游商業授權）。

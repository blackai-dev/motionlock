<div align="center">

<img src="assets/icon.svg" width="76" alt="MotionLock">

# MotionLock（繁體中文）

**幫 AI 影片鎖住動作與鏡頭——從一支參考實拍片，做出 `>20 秒` 連貫短片或 720° 商業無縫換裝。**

*支援 macOS / Linux（不支援 Windows）· 免費 Colab T4 · CLI + MCP + Agent Skills · MIT 授權*

[English](README.md) · [Colab 一鍵開白模](https://colab.research.google.com/github/blackai-dev/motionlock/blob/main/colab/MotionLock_Whitebox_Agy.ipynb) · [技術架構與實測數據](docs/ARCHITECTURE_AND_BENCHMARKS.md) · [提示詞範本](PROMPTS.md)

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
| **1. 實拍影片轉 3D 動作白模**（餵給 Flow / Muse 轉繪） | 免費 Colab T4（`GVHMR + FootLock + Blender 4.2`） | **不用** | [看工作流 1](#1-實拍影片--3d-動作白模免費-colab) |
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
- [`skills/motionlock-colab-whitebox/`](skills/motionlock-colab-whitebox/SKILL.md) — 在 Colab 內用 `agy` 一條龍出 3D 白模。
- [`skills/motionlock-chain/`](skills/motionlock-chain/SKILL.md) — 多幕 `>20s` 尾幀串接、接縫驗片與無縫剪輯。
- [`skills/director-prompt-core/`](skills/director-prompt-core/SKILL.md) — 分鏡幾何表、繞鏡避坑詞庫與合規預檢。
- [`skills/acestep-colab-bgm/`](skills/acestep-colab-bgm/SKILL.md) — 免費 Colab T4 跑 ACE-Step 1.5（MIT）生成指定 BPM／秒數配樂並無損 `-14 LUFS` 混音上片。

---

## 1. 實拍影片 → 3D 動作白模（免費 Colab）

在**免費 Google Colab T4** 上直接跑完世界座標動捕（**GVHMR + 自動地面拉平 + 保跳躍腳部鎖定**）與無頭 Blender 4.2 Cycles 360° 繞拍白模。

1. 點擊開啟：[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blackai-dev/motionlock/blob/main/colab/MotionLock_Whitebox_Agy.ipynb)，切到 **執行階段 → 變更執行階段類型 → T4 GPU**（亦支援 L4 / A100）。
2. 按 **Step 1**（啟動 GPU）與 **Step 2**（點按鈕直接從電腦上傳 `.mp4` 與免費註冊下載的 `SMPLX_NEUTRAL.npz`：[smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de/)，免手動建 Drive 路徑）。
3. 按 **Step 3**：下拉選 **1 個風格 Preset**（`Reels 3/4 鈷藍蛋頭＋平滑跟拍`／`全身無縫棚`／`原片運鏡`／`經典泥灰網格`）→ 算完自動下載白模 MP4＋附可直接貼進 Flow／HappyWan 的提示詞；換風格重拍會自動複用快取 `.npz`，不必重抽動作。

> 內建 T4 防踩雷：GVHMR 抽完 `.npz` **立刻先備份進 Drive** 才進 Blender（也支援 `RENDER_ONLY_NPZ` 只出骨架）、`STATIC_CAM=0` 遇 `pycolmap` 不相容會自動降級不崩潰，Blender 預設開啟 OptiX/CUDA GPU 去噪（`FAST_T4=1`）。

- **選配 2026 新世代白模升級（`smpl_3d/colab_convert_anny.py`）與 v4 全身＋42 點雙手棚拍管線（`smpl_3d/colab_whitebox_v4_anny.py`）**：
  - 已有 `.npz` 可用 `smpl_3d/colab_convert_anny.py` 快速升級成 **NAVER ANNY v0.6（Apache 2.0、13,718 頂點、預設免審查網格）**（平均誤差約 9 mm），並用語意滑桿換體型（`--preset fitted | idol_slim | athletic_female | athletic_male | stylized_teen` 或 `--height / --weight / --muscle`）。
  - 遇到切鏡、走路進場、腳部半出鏡或雙手胸前交疊舞蹈時，可直接跑 v4 世界座標全序列聯合優化管線（`smpl_3d/colab_whitebox_v4_anny.py` + `smpl_3d/blender_studio_anny.py`，完整數學規格見 [`docs/WHITEBOX_V4_MATH.md`](docs/WHITEBOX_V4_MATH.md)）：整合 RTMPose-WholeBody 133 點 SimCC/Hampel 清洗、雙手貼合／平行掌面／球體 SDF 防穿模、65/35 前臂 Swing-Twist 分解與目標體型直接貼地優化，輸出 100% Apache-2.0 ANNY `.npz` 與雕塑棚燈 MP4。

#### 三段式解耦架構（為什麼 `.npz` 只需抽一次）

**Stage 1（抽 3D 動作）**與 **Stage 2（進攝影棚算圖）**透過 `.npz` 幾何檔完全解耦。想換白模顏色、無臉平滑蛋頭、無縫灰棚，或切換全身／3/4 半身跟拍鏡位，**完全不必重跑姿態估計**：

```mermaid
flowchart TD
    SRC["原始實拍影片 (.mp4)"] --> S1

    subgraph S1["Stage 1: 抽 3D 動作 (Colab GPU — 只需跑一次)"]
        direction TB
        E1["smpl_3d/colab_extract_gvhmr.py
        GVHMR 粗抓 3D 骨架 (.pt)"]
        E2["smpl_3d/colab_whitebox_v4_anny.py
        RTMPose 133點 (雙手42點) + FootLock
        世界座標聯合最佳化 -> NAVER ANNY 3D 網格"]
        E1 --> E2
    end

    S1 --> NPZ["可重複使用 3D 幾何檔 (.npz)
    verts (T x 13718 x 3) · faces · root_traj · cam_loc/rot_anim"]
    NPZ --> S2

    subgraph S2["Stage 2: 虛擬攝影棚算圖 (Colab GPU — 隨時換設定重拍)"]
        direction TB
        B1["smpl_3d/blender_studio_anny.py (Blender 4.2 Cycles)
        MANNEQUIN_COLOR = clay | cobalt | crimson | white
        FACELESS_EGG_HEAD = 0 | 1 (無臉蛋頭防串臉)
        FLOOR_MODE = grid | cyclorama (無縫灰棚)
        CAM_MODE = full_body_studio | three_quarter_studio | match_source_anim
        STUDIO_CAM_FOLLOW = smooth | pan | lock (平滑跟拍)"]
    end

    S2 --> WM["棚拍白模影片 (.mp4)
    全身或原生 3/4 半身、全程置中"]
    WM --> S3["Stage 3: AI 影片二創換皮 (Google Flow / HappyWan / Seedance)
    白模 .mp4 + @角色圖 + @場景圖 + 5 段式提示詞模板"]
    S3 --> FINAL["最終真人 / 商業成片 (.mp4)"]
```

- **一鍵 Colab 執行腳本**：[`smpl_3d/scripts/run_colab_v4.sh`](smpl_3d/scripts/run_colab_v4.sh)（自動 A100 → L4 → T4 降級並保證關機釋放）。
- **商業級 5 段式白模二創提示詞模板**：[`skills/director-prompt-core/references/whitemodel-restyle-template.md`](skills/director-prompt-core/references/whitemodel-restyle-template.md)。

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
python3 -m pytest -v chain/ smpl_3d/test_motionlock_v03.py smpl_3d/test_anny_backend.py smpl_3d/test_whitebox_v4.py smpl_3d/test_blender_studio_anny.py tools/test_showcase_kit.py
```

---

## 致謝與授權

- 導演分鏡規則與避坑詞庫精簡自 [Emily2040/seedance-2.0](https://github.com/Emily2040/seedance-2.0)（MIT，見 [`skills/director-prompt-core/references/LICENSE`](skills/director-prompt-core/references/LICENSE)）。
- 片尾字卡與掃光緩動曲線（`#005`、`#022`、`#024`）移植自 [showheyohtaki/motion-prompt](https://github.com/showheyohtaki/motion-prompt)（MIT）。
- 720° 綠幕幀庫、180° 背面高速換裝與中段永不歸零緩漂色卡曲線靈感來自 [@XinWEN2001](https://x.com/XinWEN2001/status/2128344668639490190)。
- Colab 世界座標 3D 動捕執行期串接 [zju3dv/GVHMR](https://github.com/zju3dv/GVHMR)；133 點全身與雙手 2D 錨點執行期串接 [Tau-J/rtmlib](https://github.com/Tau-J/rtmlib) / OpenMMLab RTMPose（Apache-2.0）；104 骨骼原生白模網格執行期串接 [naver/anny](https://github.com/naver/anny)（Apache-2.0）。
- Colab 免授權費 AI 配樂執行期串接 [ACE-Music/ACE-Step-1.5](https://github.com/ACE-Music/ACE-Step-1.5)（MIT）。

### 授權邊界說明（License Boundary）
- **本專案程式碼與 Skills**：[MIT License](LICENSE)（`blender_*.py` 為透過 `blender --background --python` CLI 外部呼叫之獨立 MIT 腳本，本專案不散佈任何 Blender/GPL 二進位檔或衍生碼）。
- **v4 匯出之 ANNY `.npz` 網格資產**：**Apache-2.0**（`NAVER Corp. ANNY`，`rig="anny", topology="anny"`，13,718 頂點／27,420 三角面，**零匯出任何 SMPL-X 或 MANO 拓撲、頂點或姿態／體型參數**）。
- **使用者自備之上游模型權重（`GVHMR` 與 `MPI SMPL-X`）**：本專案**絕不打包或散佈**任何第三方預訓練權重。於 Colab 執行期載入使用者自備之 MPI `SMPLX_*.npz` 與 `zju3dv/GVHMR` 權重作為臨時運動學初值橋樑時，該執行流程仍受上游 MPI SMPL-X 與 GVHMR 非商用研究授權條款約束；如需用於商業製作，請自行向上游權利人（如 Meshcapade）取得商業授權。

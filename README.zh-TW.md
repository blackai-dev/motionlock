> [!IMPORTANT]
> **全新主力繼任專案 -> [`blackai-dev/orbit-mannequin`](https://github.com/blackai-dev/orbit-mannequin)**
> 想用免註冊 SMPL-X 的免費 Colab T4「`0° -> +145°` 自由環繞運鏡 3D 灰模」＋ ComfyUI 實測網頁拖拉版 MiniMax H3 / RelayVSR x2 工作流＋ AI Agent Skill？請直接移步 **`orbit-mannequin`**。本舊專案保留不刪，確保原本 ANNY v4 連結不失效。

<div align="center">

<img src="assets/icon.svg" width="76" alt="MotionLock">

# MotionLock

**在 Google Colab 自製專業 3D 動作白模 —— 直接丟進 MiniMax H3、Google Flow、HappyWan、Seedance 生成動作 1:1 對齊的 AI 影片。**

*MIT 程式碼 · 穩定版多人 3 鍵 Colab（ANNY v4）· 實驗性零 SMPL 單人 CLI（GEM-X / SOMA-X）· 內附可直接貼上的提示詞*

[English](README.md) · [**▶ 開啟 3 步傻瓜 Colab 白模工坊**](https://colab.research.google.com/github/blackai-dev/motionlock/blob/main/colab/MotionLock_Whitebox_Agy.ipynb) · [**🎬 看 X 實測成片對比（Flow vs. HappyWan）**](https://x.com/vincentjuan0507/status/2131199792034332893)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blackai-dev/motionlock/blob/main/colab/MotionLock_Whitebox_Agy.ipynb)
[![X 實測對比](https://img.shields.io/badge/Watch%20Demo%20on%20X-Flow%20vs%20HappyWan-000000?style=flat-square&logo=x)](https://x.com/vincentjuan0507/status/2131199792034332893)
[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a?style=flat-square)](LICENSE)
[![Tests](https://github.com/blackai-dev/motionlock/actions/workflows/tests.yml/badge.svg)](https://github.com/blackai-dev/motionlock/actions/workflows/tests.yml)

<br>

<table>
  <tr>
    <td align="center" width="46%">
      <img src="assets/gemx_3q_faced_gray_preview.gif" width="230" alt="GEM-X SOMA 單人中性霧面灰白模，Blender 原生 3/4 相機"><br>
      <sub><b>1. 實驗預覽：GEM-X / SOMA-X（單人 CLI）</b><br>中性霧面灰 · Blender 原生 3/4 相機（+35°、50 mm）· 24 fps · 零 SMPL<br>8.7 秒，736×1280。多人與 3 鍵 Colab 請用下方穩定版 ANNY v4。</sub>
    </td>
    <td align="center" width="54%">
      <img src="assets/ep11_dual_world.gif" width="360" alt="3D 白模丟進 AI 影片生成"><br>
      <sub><b>2. 丟進 MiniMax H3 / Google Flow / HappyWan / Seedance</b><br>完全一樣的舞步動作 → 任意換角色、服裝與場景</sub>
    </td>
  </tr>
</table>

</div>

---

## 為什麼自己免費做白模？

- **免費 Colab T4 就能跑，不用買白模包**：不必花錢買現成白模包、不用買顯卡，把自己的舞蹈／動作參考片轉成乾淨的 3D 動作參考。上游模型授權仍適用，見下方[授權邊界說明](#授權邊界說明license-boundary)。
- **專為 AI 影片二創設計（MiniMax H3 / Flow / HappyWan / Seedance）**：
  - **無臉平滑蛋頭** *（ANNY v4）*：避免 AI 偷抄原片長相或髮型。
  - **中性霧面灰＋無縫灰背景**：主體邊界乾淨，AI 不會亂抄地板格線。*（ANNY v4 另可用 `MANNEQUIN_COLOR` 指定鈷藍／緋紅。）*
  - **平滑跟拍不走偏** *（ANNY v4）*：舞者橫向走位一樣全程鎖在正中間（可選 **3/4 半身** 或 **全身棚拍**）。實驗性 GEM-X 路徑使用固定的原生 3/4 相機。
- **直接看實測成片與花費對比**：同一支 15 秒白模丟 **Google Flow vs. HappyWan** 的成片效果、像不像本人與實際美金成本（以穩定版 ANNY v4 路徑製作），直接看 [**@vincentjuan0507 X 實測貼文**](https://x.com/vincentjuan0507/status/2131199792034332893)。

<p align="center">
  <img src="assets/pro_mannequin_old_vs_new.jpg" width="880" alt="舊版白模 vs 新版商業級白模"><br>
  <sub><b>ANNY v4 · 每組左圖（舊版）</b>：帶五官＋地板格線＋越走越偏左 · <b>每組右圖（新版）</b>：無臉蛋頭＋無縫灰棚＋全程置中平滑跟拍</sub>
</p>

---

## 怎麼用：穩定多人路徑（ANNY v4 · 點 3 下）

> 這個 notebook 跑的是穩定版 **ANNY v4 + GVHMR**，需要自備 MPI `SMPLX_NEUTRAL.npz`。實驗性零 SMPL 的 **GEM-X** 單人 CLI 見 [`docs/GEMX_SINGLE_PERSON.md`](docs/GEMX_SINGLE_PERSON.md)。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blackai-dev/motionlock/blob/main/colab/MotionLock_Whitebox_Agy.ipynb)

1. 點上方 **Open In Colab** → 選單切到 **執行階段 → 變更執行階段類型 → T4 GPU** *（免費版可跑；L4 / A100 更快）*。
2. 按 **Step 1**（啟動 GPU）與 **Step 2**（直接從電腦上傳 `.mp4` 與免費註冊下載的 `SMPLX_NEUTRAL.npz`：[smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de/)）。
3. 按 **Step 3**，下拉選 **1 個風格**：
   - **MiniMax H3 / Seedance 2.5（3/4 中性霧灰 · 24fps + 17k+5）** *（預設 — 單人與多人皆輸出中性霧灰避免色偏，原生 `736×1280`、`24 fps` 並自動對齊 H3 的 `17k+5` 幀數網格）*
   - **MiniMax H3 / Seedance 2.5（全身中性霧灰 · 24fps + 17k+5）** *（同 H3 24 fps 霧灰規格，改全身構圖）*
   - **Reels / Dance Face-Swap** *（3/4 半身、30 fps 霧面鈷藍無臉蛋頭、平滑跟拍 — 丟 Flow／HappyWan 最推薦）*
   - **Full-Body Studio** *（全身含地面接觸影、平滑跟拍）*
   - **Match Original Camera** *（1:1 還原原片構圖）*
   - **Classic Clay + Floor Grid** *（經典泥灰＋地板格線）*

跑完直接顯示 6 幀預覽、**自動下載白模 MP4**，並依所選風格自動印出對應的 **MiniMax H3（`<Video 1>` 結構化格式）** 或 **Google Flow／HappyWan／Seedance** 提示詞。

> **換風格不用重等**：同一支影片想同時出「MiniMax H3 24fps 灰模」跟「Flow 30fps 藍模」，改選單再按 Play 就會直接複用已抽好的 3D 檔做重採樣與重拍。

---

## 流程一覽

*下圖為穩定版 ANNY v4 的 3 鍵 Colab 流程。實驗性 GEM-X 路徑走 CLI（`gemx_single_runner.py` → `gemx_to_blender_npz.py` → `blender_studio_gemx_single.py`）。*

```mermaid
flowchart LR
    A["你的參考影片 (.mp4)"] --> B["Stage 1：抽 3D 動作
    (免費 Colab GPU · 只跑一次)"]
    B --> C["可重複用 3D 檔 (.npz)"]
    C --> D["Stage 2：攝影棚出片
    (24fps H3 灰模 / 30fps Flow)"]
    D --> E["專業白模 (.mp4)"]
    E --> F["Stage 3：MiniMax H3 /
    Google Flow / HappyWan / Seedance
    (+ 角色圖與場景圖)"]
```

---

<details>
<summary><b>開發者與 AI Agent 進階用法（CLI、MCP、完整參數、長片串接與測試）</b></summary>

### 交給 AI Coding Agent（Claude Code / Cursor / Antigravity）
```bash
git clone https://github.com/blackai-dev/motionlock.git
cd motionlock
pip install -r requirements.txt
python3 -m chain.cli mcp-config
```

- **實驗性單人路徑（`smpl_3d/gemx/`，NVlabs GEM-X + SOMA-X）**：真 3D 動作，用 Blender 原生 3/4 相機渲染中性霧面灰網格，不載入任何 SMPL / SMPL-X / MANO。目前只有 CLI，沒有 Colab notebook。細節、預設值與實測數字見 [`docs/GEMX_SINGLE_PERSON.md`](docs/GEMX_SINGLE_PERSON.md)（含與 ANNY v4 的 MiniMax H3 受控對照：單一片段、單一 seed、目視比較）。上游權重由使用者執行期自行下載，不打包。**商用尚未釐清**，見 [`docs/GEMX_LICENSE_AUDIT.md`](docs/GEMX_LICENSE_AUDIT.md)。
  - **執行（T4 約 2.5–5 分鐘／12–15 秒片；預設 yaw +35°、50 mm、24 fps）**：`python smpl_3d/gemx/gemx_single_runner.py --video clip.mp4 --gemx-root GEM-X --detector-onnx yolox_x_coco.onnx --out geom.npz` → `python smpl_3d/gemx/gemx_to_blender_npz.py --geom geom.npz --out blender.npz` → `smpl_3d/gemx/blender_studio_gemx_single.py`（中性霧面灰、3/4 相機）。偵測器請用 Megvii `yolox_x` COCO；GEM-X 預設的 `yolox_humanart.onnx` 為非商用，不可使用。
  - **已知限制**：測 3 支片，1 支通過我們的嚴格動作檢查。靜態機位、中等動作的單人片效果最好；快速全身旋轉與移動相機目前會有姿態誤差與抖動。多人或移動相機請用 ANNY v4。數字見 [`docs/GEMX_SINGLE_PERSON.md`](docs/GEMX_SINGLE_PERSON.md)。
- **內建 Agent Skills（`skills/`）**：[`motionlock-colab-whitebox`](skills/motionlock-colab-whitebox/SKILL.md) · [`director-prompt-core`](skills/director-prompt-core/SKILL.md)（含 [5 段式白模二創提示詞](skills/director-prompt-core/references/whitemodel-restyle-template.md)）· [`motionlock-chain`](skills/motionlock-chain/SKILL.md)（`>20s` 尾幀串接）· [`acestep-colab-bgm`](skills/acestep-colab-bgm/SKILL.md)（免費 Colab 配樂）。
- **批次 CLI 腳本**：[`smpl_3d/scripts/run_colab_v4.sh`](smpl_3d/scripts/run_colab_v4.sh)（支援 `CAM_MODE`、`STUDIO_CAM_FOLLOW`、`MANNEQUIN_COLOR` 含逗號多色指定如 `cobalt,crimson`、`FACELESS_EGG_HEAD`、`FLOOR_MODE`、`BODYKUN_JOINTS`、`MAX_PERSONS` 預設 `1`／設 `2..4` 啟用多人共用世界座標與自動對比色 `cobalt → crimson → emerald → amber`、`MIN_TRACK_RATIO`）· 驗收工具：`python3 -m chain.cli compare` 與 `cuts`。
- **技術細節、數學規格與實驗工具**：[`docs/ARCHITECTURE_AND_BENCHMARKS.md`](docs/ARCHITECTURE_AND_BENCHMARKS.md) · [`docs/WHITEBOX_V4_MATH.md`](docs/WHITEBOX_V4_MATH.md) · [`docs/GRAYBOX_EVAL_PROCEDURE.md`](docs/GRAYBOX_EVAL_PROCEDURE.md)（影片引擎白模評測流程） · [`PROMPTS.md`](PROMPTS.md)。

### 執行測試
```bash
pip install pytest
python3 -m pytest -v chain/ smpl_3d/test_motionlock_v03.py smpl_3d/test_anny_backend.py smpl_3d/test_whitebox_v4.py smpl_3d/test_blender_studio_anny.py smpl_3d/test_multi_person.py smpl_3d/gemx/test_gemx_license_guard.py smpl_3d/gemx/test_gemx_defaults.py tools/test_showcase_kit.py
```

</details>

---

## 致謝與授權

- 導演分鏡規則與避坑詞庫精簡自 [Emily2040/seedance-2.0](https://github.com/Emily2040/seedance-2.0)（MIT，見 [`skills/director-prompt-core/references/LICENSE`](skills/director-prompt-core/references/LICENSE)）。
- Colab 世界座標 3D 動捕執行期串接 [zju3dv/GVHMR](https://github.com/zju3dv/GVHMR)；2D 全身與雙手錨點執行期串接 [Tau-J/rtmlib](https://github.com/Tau-J/rtmlib) / OpenMMLab RTMPose（Apache-2.0）；104 骨骼原生白模網格執行期串接 [naver/anny](https://github.com/naver/anny)（Apache-2.0）。
- 實驗性單人 3D 動捕執行期串接 [NVlabs/GEM-X](https://github.com/NVlabs/GEM-X) 與 [NVlabs/SOMA-X](https://github.com/NVlabs/SOMA-X)（程式碼 Apache-2.0，含單檔例外；權重為 NVIDIA Open Model License，基於 Meta SAM 3D Body 與 DINOv3），偵測器為 Megvii [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) `yolox_x` COCO（Apache-2.0）。
- Colab 免授權費 AI 配樂執行期串接 [ACE-Music/ACE-Step-1.5](https://github.com/ACE-Music/ACE-Step-1.5)（MIT）。
- 其他後製實驗工具（`tools/`）靈感來自 [showheyohtaki/motion-prompt](https://github.com/showheyohtaki/motion-prompt)（MIT）與 [@XinWEN2001](https://x.com/XinWEN2001/status/2128344668639490190)。

### 授權邊界說明（License Boundary）
- **本專案程式碼與 Skills**：[MIT License](LICENSE)（`blender_*.py` 為透過 `blender --background --python` CLI 外部呼叫之獨立 MIT 腳本，本專案不散佈任何 Blender/GPL 二進位檔或衍生碼）。
- **實驗性 GEM-X / SOMA-X 單人路徑**：本專案的包裝程式碼為 MIT；上游 GEM-X / SOMA-X 程式碼為 Apache-2.0，含單檔例外。上游權重（NVIDIA Open Model License + Meta SAM License + DINOv3 License）由使用者執行期自行下載，不打包，請遵守上游條款。**商用狀態尚未釐清**（待辦項見 [`docs/GEMX_LICENSE_AUDIT.md`](docs/GEMX_LICENSE_AUDIT.md)）。不載入任何 SMPL / SMPL-X / MANO 或 Human-Art 權重。
- **v4 匯出之 ANNY `.npz` 網格資產**：**Apache-2.0**（`NAVER Corp. ANNY`，`rig="anny", topology="anny"`，13,718 頂點／27,420 三角面，**零匯出任何 SMPL-X 或 MANO 拓撲、頂點或姿態／體型參數**）。
- **使用者自備之上游模型權重（`GVHMR` 與 `MPI SMPL-X`）**：本專案**絕不打包或散佈**任何第三方預訓練權重。於 Colab 執行期載入使用者自備之 MPI `SMPLX_*.npz` 與 `zju3dv/GVHMR` 權重作為臨時運動學初值橋樑時，該執行流程仍受上游 MPI SMPL-X 與 GVHMR 非商用研究授權條款約束；如需用於商業製作，請自行向上游權利人（如 Meshcapade）取得商業授權。

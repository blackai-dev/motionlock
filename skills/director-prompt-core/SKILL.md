---
name: director-prompt-core
description: Distilled AI video directing discipline extracted from Emily2040/seedance-2.0 (MIT). Use before writing multi-shot commercial, narrative, or action video prompts (Muse, Seedance, Flow/Veo, Sora, Kling) to enforce story causality (Director's Read), spatial geometry (Shot Table), literal actor/prop direction (zero idiom traps), per-shot lock lines, camera-move selection + troubleshooting, and moderation pre-screening.
---

# Director Prompt Core (Seedance 2.0 Distilled Edition)

> Distilled from [Emily2040/seedance-2.0](https://github.com/Emily2040/seedance-2.0) (MIT License — see `references/LICENSE`). Pair with `motionlock-chain` (3D motion lock + local FFmpeg tail-frame chaining) and `motion-prompt` (camera & kinetic title codes).

## 5 Non-Negotiable Directing Gates

### 1. Director's Read (Causality Before Visuals)
Before drafting prompts, write 2 lines internally:
- **Commercial / Non-narrative**: What is the single product proof + viewer takeaway? Cut every prop/beat that doesn't serve it (e.g., no random salad/oil in a sneaker or apple spot).
- **Narrative**: What is the visible situation by shot 2, the turn, and who holds the final beat?
See `references/directors-read.md` if scene intent feels muddy.

### 2. Shot Table First (Prevent Teleporting & Spatial Drift)
For any multi-act / multi-shot video (>1 shot), lay out a compact table BEFORE prose:
`| Act | Time | Camera & Side | Subject Position & Action | Key Prop (Hand/Foot) | Lock Line (Light / Outfit / Footwear / Setting) |`
Verify every crossing or spatial move happens on screen (no unexplained jump cuts). See `references/shot-table.md`.

### 3. Direct for the Model (Literal, Alive, Never Figurative)
- **No idioms/similes**: Never write `his face fell`, `air freezes`, `like someone`, `臉色一沉`, `空氣凝固`. Write **plain feeling + 1 physical anchor** (e.g., `focused, jaw clenched, eyes locked on the rim`). Check `references/direction-traps.json`.
- **Never freeze the world**: Never write `nobody moves`, `time stands still`, `都不動`. Describe living idle motion (mist drifting, chain-link fence vibrating, chest heaving, jersey rippling).
- **One primary action per shot**: Don't cram 4 actions into 6 seconds; give 1–2 crisp continuous kinetic moves.
- **Prop work = hand/foot contact**: Write the exact hand/foot interaction (`right palm snaps the worn leather ball across his knees`, `carbon-fiber forefoot plants hard on damp concrete`).
- **No involuntary accidents as endpoints**: Don't prompt `slips`, `drops by accident`, `coat catches in door` — video models stage accidents as deliberate acts.
- **Color is physical light, not mood**: Write `warm amber sodium floodlight + cool cyan rim light`, not `dramatic atmosphere`.

### 4. Per-Shot Lock Line (Mandatory Closer)
Video models forget lighting, wardrobe, shoes, and geography across acts. Close EVERY act prompt with a compact **Lock Line** restating:
1. Exact lighting sources & color temperature
2. Exact subject identity, outfit, and hero product details (e.g., black-red carbon sneaker + white/silver air-cushion sole)
3. Exact spatial location & camera side

### 5. Moderation Pre-Screen
Before sending to Muse / Flow / Seedance, scan for trigger words (weapons, injuries, real celebrity likeness, third-party trademarks like Nike/Jordan/Adidas). Rewrite benign drama cleanly without trigger terms; never use trademarked logos. See `references/moderation-prescreen.md`.

### 6. Hybrid Routing & Orbital Showcase Discipline (4 Production Upgrades)
- **Route by motion physics**:
  - **Complex locomotion / combat / sports** (jumps, footwork, camera-body coupling) → **MotionLock 3D white-model** (`motionlock-chain`).
  - **Frozen/posed product 360°/720° showcase or outfit/colorway swap** → **Pure Chroma-Green (`#00B140`) 720° orbital video → 1°-indexed transparent RGBA frame-bank** (`tools/greenscreen_framebank.py`) + Canvas/Remotion compositing.
- **Zero negative `"turntable"` words**: Never prompt `invisible turntable / no black disc / 旋轉托盤` — models ignore negation and draw a black pedestal that clips shoe soles. Prompt positive camera physics: `Bullet-time 720° orbital camera revolving clockwise around frozen posed subject on flat uniform chroma-green (#00B140) floor, >=12% pure green margin below soles`.
- **Anti-"Mona Lisa" orbital eye-lock**: During orbital/bullet-time shots, explicitly lock: `eyes and gaze strictly fixed straight ahead past nose tip; head turns 40° -> gaze turns 40° with it; never side-eye the lens; zero blinking`.
- **180° peak-velocity seam hide**: Hide outfit/product swaps strictly on the **180° pure-back frame at peak angular velocity** (max directional motion blur), never on slow front-facing frames.
- **Anti-PPT kinetic curve (Never zero velocity mid-hold)**: Overlay cards/titles in `tools/motion_title_card.py` must follow **Fast entry → Slow continuous drift (never dead-stop at `0 px/s`) → Fast exit** (`--preset swatch-sweep` for flying swatch/product cards; built-in subtle breathing drift on `mask-reveal` & `impact-slam`).
- **3D Mannequin & Restyle Upgrades (inspired by `gnipbao/video-to-mannequin`, MIT + Ep16 Flow findings)**:
  - **Multi-character Red/White color-coding**: For 1v1 / multi-person MotionLock 3D white-models (e.g., basketball defender, combat duo), tint the hero protagonist mesh solid crimson-red and secondary characters pure white (just as high-contrast product zones are color-coded) to stop identity/outfit swapping in Flow/Muse restyling.
  - **Moderation-safe fitted wardrobe phrasing**: Never describe SMPL/ANNY white-models as bare/nude/skin-tight bodysuit in prompts; explicitly specify clear fitted athletic tee/jersey + shorts/pants boundaries to prevent false-positive safety rejections.
  - **Silent video generation + lossless local audio mux**: When source footage or BGM already has clean audio, disable model audio generation (where supported) and mux the original track locally via `ffmpeg -c:a copy` to save credits and avoid copyright blocks.
  - **Orbital camera anti-wallpaper rule**: Never pass a full-scene character ref with a static background (e.g., fixed backboard/poles) into a 3D orbital bullet-time shot — Flow/Muse will pin the background flat and spin the actor in place. Use a tight background-free character/product ref + asymmetric 3D court landmarks (single-side bright backboard, 3-point arc) in the whitebox so background parallax forces true camera orbit.

### 7. Camera-Move Pick & Segment Template (merged from lonely-dance-lab/ai-video-guide, MIT)
- **One main camera move per segment**: pick from `references/camera-moves.md` (each move lists 適合 / 提示詞寫法 / 別用). Two or three moves in one segment → the model follows one and improvises the rest; split into the next segment instead.
- **Four-part segment prompt**: 運鏡 / 主體 / 環境微動態 / 節奏, then the Lock Line. Template in `references/segment-template.md`.
- **Continuity check before chaining**: the previous segment's END camera position must equal the next segment's START (behind-subject → start behind-subject, or make "orbit to side" the main move). Mismatch → fix the Shot Table "Camera & Side" column, not the prose.
- **Long-take order**: 開場交代 → 跟隨主體 → 高潮 → 收尾. Whip pan only at segment end; pan ≤90°; no fast pull-back from a face close-up; ramp FPV speed slow→fast.
- **Retry cap**: the same segment is retried at most 2 times. Before each retry state what was wrong, the likely cause, and what changed (`references/troubleshooting.md`). After 2 failures stop and ask the user; record successes and failures honestly. Never reword to dodge moderation.

### 8. Commercial White-Model Video Replacement (Anti-Leak & Anti-ID-Drift)
When restyling any 3D white/cobalt mannequin video (`@原视频`) into photorealistic footage (Flow `omni-1.2`, HappyWan `Omni reference`, Seedance, Kling):
- **Dual-ref mandatory (`@角色图` + `@场景图片`)**: Never rely on text alone for the replacement scene — always attach an explicit scene reference image and explicitly forbid reverting to the mannequin's bright/gray studio backdrop across close-ups, pull-backs, and 360° turns (`不得突然恢复亮背景`).
- **Faceless egg-head + seamless cyclorama render**: Prefer rendering ANNY meshes with `FACELESS_EGG_HEAD=1 FLOOR_MODE=cyclorama MANNEQUIN_COLOR=cobalt` (hero) / `white` (secondary) and optional `BODYKUN_JOINTS=1` in `smpl_3d/blender_studio_anny.py` so sculpted mesh facial anatomy cannot pull/drift `@角色图` identity and floor grid tiles cannot leak.
- **5-block replacement contract + body-neutral & multi-cut guard**: Lock duration (no stretch/loop), subject + contour-isolation (`不要参考原视频的人物发型服装轮廓，禁止变形、禁止身份漂移、禁止参考图之间的融合`), age-proportion-only body wording (zero sexualized curve/tight-fit cues), frame-exact motion/timing, camera/framing lock, environment/lighting persistence, and per-cut timeline + continuity handoff for fast-cut clips (`python3 -m chain.cli cuts`). Full ZH/EN templates in `references/whitemodel-restyle-template.md`.

## Reference Files (Load Only When Needed)
- `references/direct-for-the-model.md` — Full 10-rule literal directing handbook
- `references/direction-traps.json` — Multilingual banned figurative/freeze & orbital negative traps
- `references/shot-table.md` — Geometry & blocking table format
- `references/directors-read.md` — Narrative vs non-narrative intention gate
- `references/moderation-prescreen.md` — Pre-generation safety wording filter
- `references/camera-moves.md` — ~25-move camera dictionary + long-take order + continuity check
- `references/segment-template.md` — Four-part per-segment prompt (camera / subject / ambient / rhythm + Lock Line)
- `references/troubleshooting.md` — Symptom → cause → fix table (incl. our own orbital / freeze / moderation pitfalls)
- `references/whitemodel-restyle-template.md` — 5-block commercial white-model video-replacement prompt (ZH/EN) + Blender pro mannequin flags
- `references/LICENSE.ai-video-guide` — MIT notice for the merged material

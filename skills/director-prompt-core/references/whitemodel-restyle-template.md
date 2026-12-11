# White-Model Video-Replacement Prompt Template (Commercial Pro Edition)

> Distilled from commercial white-model choreography workflows (AIGC Zuo Jun) + MotionLock v4 Flow/HappyWan side-by-side tests (Dec 2026) + multi-cut & body-neutral moderation discipline inspired by [DASungta/mannequin-master](https://github.com/DASungta/mannequin-master) (MIT). Use whenever transforming a 3D white/cobalt mannequin reference video (`@原视频`) into a photorealistic actor in a new scene (`@角色图` + `@场景图片`).

## Why Standard Prompts Fail on 3D White Models
1. **Late-clip gray-wall leak** (e.g., 10s–15s on Google Flow): Describing the environment in text alone lets the model drift back toward the bright/gray studio wall behind the white model during turns or pull-backs.
   - **Fix**: Always attach an explicit **`@场景图片`** reference AND lock `"全部不沿用@原视频 白模原片的纯白或灰色背景... 近景、拉远以及人物转身过程中均延续同一环境，不得突然恢复亮背景"`.
2. **Face-ID drift & hair/outfit contour bleed**: Realistic sculpted faces on 3D meshes (or silhouette outlines) pull the actor away from `@角色图`, and multiple refs bleed together.
   - **Fix**: Render the white model with **`FACELESS_EGG_HEAD=1` + `FLOOR_MODE=cyclorama` + `MANNEQUIN_COLOR=cobalt`** (hero) / `white` (secondary), AND explicitly ban contour inheritance + cross-ref blending.
3. **Timing / cut drift**: Models speed up, loop, or re-crop dance moves unless strictly locked frame-for-frame.

---

## 5-Block Pro Template (Chinese — HappyWan / Seedance / Kling / Muse)

```text
【视频替换任务】: 输出总时长与@原视频一致。原视频内容不拉伸、不变速、不循环、不重复播放任何片段。
【主角人物】: 将原视频画面中白模（或蓝模）主角人物严格替换为@角色图。背景环境替换成参考@场景图片。
全程中心位置、身体摆放、比例、姿态、动作和画面位置必须与原视频保持一致，但是不要参考原视频的人物发型服装轮廓！
允许环境光自然影响显色，但不改变身份或服装本身的颜色。禁止变形、禁止身份漂移、禁止参考图之间的融合。
【动作与节奏】: 全部逐帧保留@原视频的原始动作编排。每个替换角色必须遵循被替换原人物完全相同的身体运动、肢体动作、头部转动、朝向、行走速度和节奏，不得添加、删除或重新调整任何动作的时间。
【镜头与构图】: 全部保持@原视频的镜头角度、镜头运动、焦距、景深和各镜头时长不变，不得重新构图、裁剪、缩放、防抖或新增切镜。
【环境与光照】: 全部不沿用@原视频白模原片的纯白或灰色背景。保留原片空间透视、队形、站位和遮挡。采用@场景图片中色调，人物面部可辨、暗部保留细节，近景、拉远以及人物转身过程中均延续同一环境，不得突然恢复亮背景。
```

---

## 5-Block Pro Template (English — Google Flow `omni-1.2` / Veo / Sora)

```text
[VIDEO REPLACEMENT]: Output duration strictly matches @SourceVideo. Do not stretch, re-time, loop, or repeat any segment.
[HERO SUBJECT]: Strictly replace the 3D mannequin hero in @SourceVideo with the exact person from @CharacterRef, and replace the entire environment with @SceneRef. Keep center placement, body proportion, pose, limb position, and screen framing identical to @SourceVideo — DO NOT inherit any hairstyle or clothing silhouette from the mannequin. Allow natural ambient light spill without shifting facial identity or outfit colors. Zero distortion, zero identity drift, zero blending between separate reference images.
[MOTION & TIMING]: Preserve 100% of @SourceVideo's frame-by-frame choreography — exact limb angles, head rotation, gaze facing, stride velocity, and beat timing. Never add, drop, or re-time any move.
[CAMERA & FRAMING]: Strictly lock @SourceVideo's camera angle, camera motion, focal length, depth of field, and shot durations. No reframing, cropping, zooming, stabilization, or extra cuts.
[ENVIRONMENT & LIGHTING]: Completely discard the white/gray studio backdrop and floor of @SourceVideo while preserving spatial perspective, blocking, and occlusion. Match @SceneRef's color palette and lighting with a readable face and retained shadow detail; hold the exact same environment unbroken through close-ups, pull-backs, and 360-degree turns — never revert to a bright or gray studio background.
```

---

## Moderation-Safe Body & Wardrobe Boundary (Run Before Generating)

- **Age-proportion only, zero sexualized body wording**: Describe mannequin/subject proportions strictly by age/stature, head-to-body ratio, shoulder width, and limb length (e.g., `adult athletic build`, `child around 11 with narrower shoulders`). Never write bust/waist/hip curves, `skin-tight`, `form-fitting`, `bodysuit`, `曲线`, `贴身`, `修身` — these words add zero motion fidelity and trigger false-positive moderation rejections (especially on dancewear or younger subjects).
- **Plain wardrobe wording**: Describe neutral regular-fit tees, shorts, or trousers cleanly separated from skin/body.
- **No actor/IP names in prompts**: Describe visible clothing and blocking, never real celebrity or copyrighted character names.

---

## Multi-Cut Timeline & Continuity Table (Fast-Cut / Multi-Shot Clips)

When `@原视频` contains multiple camera cuts (run `python3 -m chain.cli cuts source.mp4 --sheet cuts.png` first to list exact cut timestamps), add a per-cut timeline and continuity handoff so the video model preserves every cut instead of merging shots into one continuous take:

```text
【多镜头切点时间表】（严格保留每个剪辑点、景别、机位与角色左右站位；极短镜头≤0.3秒也须单列）：
- [0.00-1.20 秒]（镜头 1，中景，主角在左 / 配角在右）：起势动作与视线方向。
- [1.20-2.10 秒]（镜头 2，近景切特写，主角居中）：手臂挥出与头部转向。
- [末段]：完整播完原片最后一拍后保持结尾姿态，机位不变，不提前中断。

【切点连戏表】（写入相邻两镜提示词，防止切镜后姿势/道具瞬移）：
- 切点 镜头 1 → 镜头 2（1.20 秒）：
  - 主角：镜 1 结尾姿态/手位/道具/视线 → 镜 2 开头必须承接的一致状态 → 镜 2 后续变化
  - 环境/光照：延续同一 @场景图片 色调，不恢复亮灰背景
```

---

## Recommended MotionLock Blender Pro Render Flags (Zero Face-Drift / Zero Grid-Leak)

```bash
FACELESS_EGG_HEAD=1 \
FLOOR_MODE=cyclorama \
MANNEQUIN_COLOR=cobalt \
BODYKUN_JOINTS=0 \
blender --background --python smpl_3d/blender_studio_anny.py
```

- `FACELESS_EGG_HEAD=1`: Erases sculpted eyes/nose/lips/ears into a smooth artist-mannequin egg head locked strictly to ANNY native head topology (zero hand contamination, zero temporal flicker).
- `FLOOR_MODE=cyclorama`: Seamless curved studio cove (zero floor tile grid lines that could leak into real-world scenes).
- `MANNEQUIN_COLOR=cobalt` (or `crimson` / `white` / `clay`): Color-codes the hero protagonist cleanly apart from white backup dancers in multi-character scenes.
- `BODYKUN_JOINTS=1` *(optional)*: Adds Body-kun matte dark articulation spheres and a flush elliptical waist seam ring for crisp limb depth/twist cues on fast choreography.

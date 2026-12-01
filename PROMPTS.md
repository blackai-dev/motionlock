# MotionLock — Prompt Templates for Google Flow (`Omni 1.2 Flash`) & Grok

The core rule for multimodal motion-reference prompting is **exclusive role separation**:
- **Uploaded muted MP4 (`smpl_360_fpv_mute.mp4` or `previs_mute.mp4`)**: owns choreography, timing, sword trajectory, and camera orbit — explicitly instruct the model to completely replace the studio mannequin, dark floor disc, and gray pillars.
- **Uploaded hero keyframe image**: owns character identity, costume fabrics, lighting, and world environment.

---

## v0.2 Dual-World Prompts (3D SMPL 360° FPV White-Model)

### World A — Morning Mist Bamboo Forest (White Silk Swordswoman)
```text
Use the attached 3D white-model video strictly for exact full-body martial arts choreography, single-leg crane lift, spinning sword sweep, low final bow-stance pose, and continuous 330-degree low-angle FPV orbit camera motion. Completely remove and replace the white clay mannequin, black circular floor disc, dark studio backdrop, and gray reference cylinders with a live-action 35mm film scene matching the attached hero reference image: a composed female martial artist in flowing ivory-white silk hanfu robes with a dark jade embroidered waist sash wielding a gleaming double-edged steel Chinese jian sword with a subtle crimson tassel, performing on wet mossy flagstones in a towering misty bamboo forest at dawn. Golden volumetric sunbeams pierce drifting morning mist, loose bamboo leaves swirl with each sword sweep, natural cloth physics, realistic skin and hair motion, authentic ambient bamboo wind, crisp cloth rustle, and steel blade whoosh audio.
```

### World B — Moonlit Rain Ancient Temple Courtyard (Crimson Silk Swordswoman)
```text
Use the attached 3D white-model video strictly for exact full-body martial arts choreography, single-leg crane lift, spinning sword sweep, low final bow-stance pose, and continuous 330-degree low-angle FPV orbit camera motion. Completely remove and replace the white clay mannequin, black circular floor disc, dark studio backdrop, and gray reference cylinders with a live-action 35mm film scene matching the attached hero reference image: a fierce female swordswoman in flowing crimson-red silk martial arts robes with a dark embroidered leather waist belt wielding a gleaming double-edged steel Chinese jian sword, performing on rain-slicked ancient dark stone flagstones inside a moonlit Chinese temple courtyard at night. Convert the outer reference cylinders into weathered vermilion wooden temple pillars with warm glowing paper lanterns under cool moonlight, heavy falling rain, shimmering water splashes and fine droplet arcs trailing off the spinning blade, dramatic rim lighting, authentic heavy rain, wet footstep splashes, and crisp sword whoosh audio.
```

---

## v0.1 2D Previs Prompt (2-Character Courtyard Clash)

```text
Use the attached 2D muted motion reference video strictly for choreography, timing, 3-frame hit-stop pauses, aerial somersault downward cleave, side-swap blocking, and camera zoom/shake; completely replace all flat 2D shapes with high-detail stylized Unreal Engine 5 3D martial arts CG animation matching the attached reference keyframe image (dark crimson-black male swordsman and pale cyan-white female swordswoman in a sunlit ancient timber courtyard). Both long jian swords stay firmly in their hands throughout every clash, aerial flip, and final side-swapped stance. Crisp steel blade-clash sparks, flowing robes, kicking courtyard dust, authentic martial arts sword-clash and wind sound effects only.
```

---

## Platform Upload Checklist

### Google Flow (`Omni 1.2 Flash`) — Recommended for 360° 3D Orbit Lock
1. Open [flow.google.com](https://flow.google.com) -> open or create a project.
2. Switch mode to **Video -> Ingredients (`素材`) -> `Omni 1.2 Flash` -> `720p` -> `x 1`** (duration automatically locks to your uploaded reference video length; ~15 credits for a 5.25s clip).
3. Upload BOTH your muted reference MP4 (`smpl_360_fpv_mute.mp4`) and your hero keyframe image, attach both to the prompt, paste the prompt above, and generate.
4. *(Post-production tip)*: Flow's native audio is quiet (`-33` to `-40 dB`); normalize to `-14 LUFS` in FFmpeg and optionally layer low drum hits on sword peaks.

### Grok 720p (Free Tier)
1. Open [grok.com](https://grok.com) -> switch composer to **Create a video**.
2. Attach BOTH your muted reference MP4 and hero keyframe image in the same message, paste the prompt, and send.
3. *(Observed tradeoff)*: Grok preserves ultra-sharp 15+ Mbps film grain, exact reference faces, and loud trailer audio, but tends to over-index on the hero image and lock onto a static frontal camera rather than executing a full 360° 3D orbit.

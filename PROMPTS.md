# MotionLock — Prompt Templates for Google Flow (Omni 1.2) & Grok 720p

The key rule for multimodal motion-reference prompting is **exclusive role separation**:
- **Uploaded muted MP4 (`previs_mute.mp4`)**: owns choreography, timing, hit-stop pauses, aerial trajectory, side swap, and camera zoom/shake — explicitly instruct the model to replace all flat 2D shapes.
- **Uploaded keyframe image (`keyframe.jpg`)**: owns art style, character faces, costumes, swords, and courtyard lighting.

## Ready-to-Copy Prompt (Tested on Both Google Flow Omni 1.2 & Grok 720p)

```text
Use the attached 2D muted motion reference video strictly for choreography, timing, 3-frame hit-stop pauses, aerial somersault downward cleave, side-swap blocking, and camera zoom/shake; completely replace all flat 2D shapes with high-detail stylized Unreal Engine 5 3D Chinese Wuxia CG animation matching the attached reference keyframe image (dark crimson-black male swordsman and pale cyan-white female swordswoman in a sunlit ancient timber courtyard). Both long jian swords stay firmly in their hands throughout every clash, aerial flip, and final side-swapped stance. Crisp steel blade-clash sparks, flowing robes, kicking courtyard dust, authentic martial arts sword-clash and wind sound effects only.
```

## Platform Upload Checklist

### Google Flow (`Omni 1.2 Flash`)
1. Open [flow.google.com](https://flow.google.com) -> open or create a project.
2. Switch mode to **Video -> Ingredients (`素材`) -> `Omni 1.2 Flash` -> `720p` -> `6s` -> `x 1`**.
   - *(Note: as of Nov 2026, `gflow-cli` does not yet expose `.mp4` video `--ref` flags, while Flow's web Ingredients picker natively accepts `.mp4` uploads alongside images!)*
3. Upload BOTH `previs_mute.mp4` and your style keyframe image, add both to the prompt, paste the prompt above, and generate (~18 credits for 6s @ 720p).

### Grok 720p (Free Tier)
1. Open [grok.com](https://grok.com) -> switch composer to **Create a video**.
2. Attach BOTH `previs_mute.mp4` and your style keyframe image in the same message.
3. Paste the prompt above and send. Wait ~1–2 minutes; open the right-hand **Created video** pane to preview/download the 720p MP4.

---
name: gemini-pro-cutout-shorts
description: Turn a short idea or script (20-30s, Chinese or English) into a 4K 60fps vertical 2D cut-out cartoon Short (Odd1sOut / "Can we throw trash in a volcano?" style) powered by a single Gemini Pro (Google AI Pro) subscription plus open-source local tooling — replacing paid Higgsfield, ElevenLabs, and paid SFX libraries with Google Flow CLI (`gflow`, Nano Banana 2.1) + local flat-colour chroma keying, Google Colab CLI running Alibaba's open-source `Fun-CosyVoice3-0.5B` for natural everyday voiceover + `faster-whisper` & 20ms RMS silence alignment, pure-Python procedural cartoon SFX, and Remotion 4 code animation (2.5D multiplane camera, squash-swap poses, projectile physics, code-drawn flat effects). Use when the user asks to create a 2D cut-out cartoon Short, replicate or adapt Danny Why's Claude Code + YouTube Shorts workflow using a Gemini Pro / Google AI Pro membership (`gflow` + Colab CosyVoice3 + Remotion), or produce an animated explainer Short without paying extra third-party image/TTS/SFX subscriptions.
---

# Gemini Pro Cut-Out Cartoon Shorts (`gflow` + Colab `CosyVoice3` + Remotion)

Build a 20–30 s vertical 2D cut-out cartoon Short (`1080×1920` comp, `60 fps`, delivered `2160×3840` 4K MP4) adapted from Danny Why's workflow so a **single Gemini Pro (Google AI Pro) membership** + open-source tools covers the entire pipeline with zero extra third-party subscriptions (no Higgsfield, no ElevenLabs, no paid SFX packs):
- **Images**: Google Flow (included in Gemini Pro / Google AI Pro) via `gflow` CLI (`nano2` / Nano Banana 2.1) on solid `#9BCFFD` backdrops + local anti-aliased flood-fill keying (`scripts/key.py`).
- **Voice & Alignment**: Google Colab (included compute via `colab` CLI) running Alibaba's open-source `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` (`inference_instruct2`) + `faster-whisper` + local 20 ms RMS silence calibration.
- **SFX**: Pure-Python `numpy` procedural cartoon/sci-fi SFX (`scripts/gen_sfx.py`), peak-normalised to `-1 dBFS` with onset/peak measurements.
- **Animation**: Remotion 4 (`2.5D` multiplane camera, zero cross-fade pose swaps, code-drawn matching flat effects).

Keep source assets in `images/<slug>/` (`beat-sheet.md`, `prompts.md`, `raw/`, `keyed/`, `qa/`) and final runtime assets only in `public/<slug>/` (`sprites/`, `vo/`, `sfx/`).

---

## 0. Prerequisites (Once)

- **Gemini Pro (Google AI Pro) account** signed in for both Google Flow and Google Colab.
- **Node 18+** + Remotion 4 (`remotion`, `@remotion/cli`, `react`, `react-dom`, `typescript`). Run `npx remotion browser ensure` once so Chrome Headless Shell is cached locally.
- **`gflow-cli >= 0.115.0`** (`uv tool install --upgrade gflow-cli`): required to match Flow's current composer UI. Verify session with `gflow auth status`.
- **`google-colab-cli`** (`uv tool install google-colab-cli`): verify with `colab sessions`.
- **Python 3** with `pillow`, `numpy`, `opencv-python` + `ffmpeg` / `ffprobe`.

---

## 1. Script & Beat Sheet (Before Generating Anything)

1. **Script rules (20–30 s)**:
   - Chinese: ~100–130 chars (5–6 crisp spoken sentences). English: ~50–70 words.
   - Start directly with a specific surprising question or statement (no "你知道吗", "Did you know?", hype words, or `!` lines that make TTS over-act).
   - Verify the central fact from authoritative sources (universities, NASA/museums, journals). Voiceover states real facts only; cartoon exaggeration stays in the visuals.
   - Frame 0 must read like a thumbnail and match the first spoken line.
2. **Beat sheet (`images/<slug>/beat-sheet.md`)**:
   - Map each spoken line to one visual beat + one physical/cartoon gag (living eyes on props, anticipation inhale, `> <` eyes, sweat drops, looping return flight).
   - Minimize hard cuts (prefer continuous 2.5D glides; cut only for reaction close-ups). End on a frame that loops seamlessly back to Frame 0.
   - Derive a minimal asset list (typically 5–6 character poses + 1–2 flying props + 1 wide set piece = ~8 images total).

---

## 2. Voice & Timestamps (Colab CLI + `Fun-CosyVoice3-0.5B`)

1. **Provision a Colab runtime** (prefer GPU from your Gemini Pro / Colab Pro compute units for 1–2 min synthesis; fall back to CPU if GPUs return temporary 503):
   ```bash
   colab new -s cosyvoice --gpu L4   # fallback order: T4 -> G4 -> A100 -> CPU (omit --gpu)
   ```
2. **Prepare `/tmp/tts_job.json`** listing ordered `{text, pause}` sentences, speaker reference text, and tone instruction (e.g. `"You are a helpful assistant. 用轻松自然、像朋友日常聊天一样的普通话男声说，语速适中，不要播音腔。<|endofprompt|>"`).
3. **Run `scripts/colab_tts_whisper.py` remotely**:
   ```bash
   colab upload -s cosyvoice /tmp/tts_job.json /content/tts_job.json
   colab exec -s cosyvoice --timeout 0 -f scripts/colab_tts_whisper.py
   ```
   Key field-tested details handled by `scripts/colab_tts_whisper.py`:
   - Installs `openai-whisper` and `wget` (required by CosyVoice + Matcha-TTS).
   - Generates a dry 16 kHz studio reference clip via `edge-tts` CLI (never `asyncio.run` inside Colab's running Jupyter loop; e.g. `zh-CN-YunxiNeural` for everyday Chinese male timbre).
   - Uses `inference_instruct2` only (2× faster and avoids short-sentence warnings from zero-shot mode).
   - Decodes audio to 16 kHz float32 `np.ndarray` via `librosa` before passing to `faster-whisper` to avoid Colab's PyAV `metadata_errors` incompatibility.
   - Aligns each sentence independently so Whisper never drops the opening line.
4. **Download & stop Colab immediately** (save compute units):
   ```bash
   colab download -s cosyvoice /content/out/vo_instruct.wav public/<slug>/vo/take1.wav
   colab download -s cosyvoice /content/out/words.json images/<slug>/words.json
   colab stop -s cosyvoice
   ```
5. **Calibrate beats (`scripts/calibrate_vo.py`)**:
   - Place VO at `0.10 s`. Run 20 ms RMS silence detection (`< -42 dB` for `>= 0.18 s`) combined with `words.json` to emit `src/<slug>/timing.ts` (`FPS = 60`, beat table `T`, `SUBTITLES`).
   - Always place loud comedy/impact SFX inside a measured inter-sentence pause (`>= 0.35 s`), never on top of spoken words.

---

## 3. Cut-Out Assets (`gflow` CLI + Local Chroma Keying)

Google Flow outputs opaque images, so generate every sprite on a **flat uniform light-blue background (`#9BCFFD`)** and key locally. For set pieces with a see-through opening (like a spaceship porthole or window), fill ONLY that interior opening with **flat neon green (`#00FF00`)** so code-drawn background layers show through with real 2.5D parallax.

1. **Generate ONE Hero character first (`t2i`)** and visually inspect it before generating any other pose:
   ```bash
   gflow image t2i "<HERO_PROMPT> <STYLE_CHAR>" \
     --model nano2 --aspect 3:4 -n 1 --project-name <slug> \
     --out-file images/<slug>/raw/pose_hero.jpg --json
   ```
   Fixed `STYLE_CHAR` suffix (keep identical across every pose):
   > Flat 2D cartoon in exactly the same drawing style as the reference image: the exact same cute simple white character with a big round head, small soft rounded body, noodle arms with simple four-finger hands and short legs with rounded feet, thick smooth black outlines of uniform weight, flat pure white fill with one subtle pale-grey shade on the left side, small solid black oval eyes, simple curved black eyebrows, no nose, no hair, no clothes, a small pink tongue only when the mouth is open. Clean bold vector-like linework, flat colours, no texture, no gradients, no text, no border, no floor shadow. Isolated on a completely flat, solid, uniform light-blue background (#9BCFFD), nothing else.
2. **Generate remaining poses, props (`1:1`), and set pieces (`4:3`) serially** using `--ref images/<slug>/raw/pose_hero.jpg` inside the same `--project <project_id>` (sleep 2 s between calls; do NOT background-parallelise `gflow` because Playwright shares one browser profile).
   - For paired reaction shots (e.g. holding breath → mouth wide open), pass BOTH `--ref raw/first_pose.jpg --ref raw/pose_hero.jpg` and demand identical head size and framing.
   - Always describe sides in image coordinates ("the hand on the RIGHT side of the image"), never "his right".
   - Save all prompts to `images/<slug>/prompts.md`.
3. **Key to crisp transparent RGBA PNGs (`scripts/key.py`)**:
   ```bash
   python3 scripts/key.py images/<slug>/raw/pose_hero.jpg images/<slug>/keyed/pose_hero.png
   # For interior green-screen window cutouts (e.g. cabin porthole):
   python3 scripts/key.py images/<slug>/raw/set_cabin.jpg images/<slug>/keyed/set_cabin.png --interior-green
   ```
   `scripts/key.py` flood-fills border-connected background, removes enclosed arm/leg holes, and un-blends the 3 px anti-aliased black-ink fringe so zero blue/green halo survives.

---

## 4. Prep: Trim, Measure & Align (`scripts/prep.py`)

Create `images/<slug>/manifest.json` listing `chars`, `closeups`, `props`, `sets`, and optional `ecc_pairs`, then run:
```bash
python3 scripts/prep.py --slug <slug> --root .
```
What it does automatically:
- Trims every character/prop PNG to alpha bounding box + `12 px` padding into `public/<slug>/sprites/` (set pieces stay full-frame).
- Measures each character's **head circle** via hole-filled Euclidean distance transform (`cv2.distanceTransform`) so every pose scales to an identical world head radius (`< 1%` variance).
- Measures **feet anchor** (bottom 3.5% median), interior porthole/window ellipse, and optional OpenCV ECC affine alignment on edited close-up pairs.
- Renders a vibrant magenta/teal QA contact sheet `images/<slug>/qa/sheet.png` overlaid with yellow head circles and cyan anchors, and emits `src/<slug>/sprites.ts`.
- **Gate**: Visually inspect `images/<slug>/qa/sheet.png` before writing animation code. Fix any keying glitch or bad pose immediately.

---

## 5. Procedural Sound Effects (`scripts/gen_sfx.py`)

Generate zero-copyright cartoon & physics WAV SFX (48 kHz, peak-normalised to `-1 dBFS`) + `sfx_meta.json` (measured `onset` and `peak` seconds):
```bash
python3 scripts/gen_sfx.py --out-dir public/<slug>/sfx --meta-out images/<slug>/sfx_meta.json
```
Mix levels beneath `0 dB` voiceover:
- Ambient room/cabin bed: `-28` to `-33 dB`
- Whooshes / subtle beds: `-21` to `-26 dB`
- Cartoon pops, clicks, impacts, catches: `-15` to `-19 dB`
- Climax comedy blast (inside a measured vocal pause): `-8` to `-11 dB`
- Target master peak: roughly `-4 dBFS`, strictly no clipping (`< -0.2 dB`).

---

## 6. Remotion 4 Animation Rules (2.5D Hand-Made Look)

- **2.5D Multiplane Camera**: `k = 1000 / (Z - cam.z)` around screen center `(540, 960)`. Typical depths: foreground rails `Z=650`, hero + flying props `Z=1000`, set piece `Z=2400`, far backdrop `Z=3800`. Interpolate zoom scale in log space (`exp(lerp(log k0, log k1, u))`). Apply `blur(3.2px)` to far layers during close-ups.
- **Pose Alignment**: Align full-body poses horizontally by `head.x` and vertically by `feet.y` (eliminates horizontal jump when arms reach out); align close-up pairs by `head.x / head.y`.
- **No Cross-Fades, No Motion Blur, No Random Jitter**:
  - Swap poses instantaneously on anticipation squash, stretch rebound, or impact catch frames.
  - Keep holds alive with subtle `0.6 Hz` breathing (`±1% scaleY`), weightless sine drift, and soft blurred contact shadows.
  - Use multi-sine sums (`13.3 Hz + 7.1 Hz`) with exponential decay for screen shake.
- **Code-Drawn Matching Effects**:
  - Match the sprites' thick uniform black ink (`#151518`) and flat colours.
  - Draw merged-outline smoke/bubbles in two passes: **all black outline circles (`r + stroke`) first, then all flat fill circles on top**. Shrink outlined puffs to zero instead of fading opacity.
  - Give objects cartoon faces (white ellipses, pupils, specular glints, `> <` squeezed eyes) and teardrop sweat drops where they heighten the gag.
  - Match flying prop return coordinates (`cx, cy, width, rot=0`) exactly to the prop drawn inside the next pose for an invisible catch swap.

---

## 7. Visual QA & 4K GPU Render

1. **Bundle once** to a fixed directory:
   ```bash
   npx remotion bundle src/index.ts --out-dir=build/bundle
   ```
2. **Render a fast 0.5× preview**, inspect a 12-beat contact sheet, and run pop scan + audio peak check:
   ```bash
   npx remotion render build/bundle <CompId> out/preview-0.5x.mp4 --scale=0.5 --gl=angle --concurrency=4
   python3 scripts/pop_scan.py out/preview-0.5x.mp4
   ffmpeg -i out/preview-0.5x.mp4 -af volumedetect -f null - 2>&1 | grep -E "mean_volume|max_volume"
   ```
   Verify every pop-scan flag corresponds to an intentional cut, swap, or stamp, and fix any framing/overlap issue before final render.
3. **Render final 4K 60fps vertical MP4**:
   ```bash
   npx remotion render build/bundle <CompId> out/<slug>-4K.mp4 \
     --scale=2 --gl=angle --image-format=png --crf=16 --pixel-format=yuv420p --concurrency=4
   ```
4. **Verify deliverable**:
   ```bash
   python3 scripts/verify_final.py out/<slug>-4K.mp4
   ```
   Done = `2160×3840` PASS, `60.00 fps` PASS, audio duration matches video, `max_volume < -0.2 dB` (around `-4 dBFS`), end-of-video motion PASS (not frozen).

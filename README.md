# MIRROR & GAZE-TEXT

Two interactive AI art installations built for local RTX-class GPUs:

1. **`mirror`** — A real-time 3D Gaussian Splatting **4-sided Pepper's Ghost** hologram installation powered by **MirrorFlow**, a custom continual-learning UV-Gaussian diffusion model built from scratch in PyTorch.
2. **`gaze-text`** — A full-screen **eye-tracked Masked Text Diffusion** installation powered by Cornell's **MDLM** (`kuleshov-group/mdlm-owt`) with live multi-viewer webcam iris tracking (`num_faces=4`) and **direct in-Transformer gaze-attention bias** inside every DiT self-attention layer.

---

## Piece 1: MIRROR (3DGS Pepper's Ghost Hologram)

Every person who steps up to view the floating 3D holographic bust is captured by 1–3 cameras inside the installation. The figure subtly mirrors their gaze, head pose, and facial expressions ("Living Mirror"), then dissolves into luminous Gaussian noise and reverse-diffuses their traits permanently into the collective gallery being — so every visitor forever reshapes the hologram for everyone who follows.

---

## Architecture Highlights

1. **Canonical 360° Head-and-Shoulders 3D Gaussian Atlas (`160 × 160` = 25,600 surface Gaussians + 2,400 luminous aura Gaussians)**
   - Front face is bound with exact barycentric coordinates to MediaPipe's official 468-vertex canonical face mesh so pupils, brows, nose, and lips align sub-pixel across every visitor.
   - Surrounding cranium, hair shell, ears, neck, and shoulders wrap seamlessly 360° with zero back seam.
   - Real-time ARKit expression blendshape deformation (blinking, jaw open, smile, brow motion) runs at 60 FPS directly on GPU.

2. **Self-Calibrating 1–3 Camera Multi-View Capture**
   - Automatically detects up to 3 V4L2 cameras (`--cameras 0,2,4` or auto-discovery).
   - Solves per-camera 3D pose directly from 468 facial landmarks (no checkerboard calibration needed).
   - Combines MediaPipe Face Landmarker + Multiclass Selfie Segmentation (hair, face skin, body skin, clothes, accessories) + GPU `fp16` Depth-Anything-V2-Small metric-aligned depth + volumetric hair radial probing + multi-camera exposure harmonization.

3. **Custom PyTorch `MirrorFlow` UV-Gaussian Diffusion Model**
   - 100% custom PyTorch 4-scale Cylindrical Residual-Attention UNet (`CylindricalConv2d` with circular azimuth wrap, Sinusoidal timestep embeddings, AdaGN conditioning, bottleneck spatial self-attention) + `GaussianIdentityEncoder` projecting visitors onto the unit hypersphere $\mathbb{S}^{63}$.
   - **Online Continual Learning with Cross-Visitor Chimeras**: When each new visitor arrives, a background CUDA worker trains the custom Rectified Flow model on batches mixing the new visitor, reservoir-sampled past gallery visitors, and feathered anatomical chimeras (eyes/brows + nose/lips + hair/shoulders from different donors) — preventing muddy "average-face" collapse.
   - **Live Animated SDEdit Reverse Diffusion**: Forward noise visually stirs the 3D Gaussians into glowing mist before 24 guided reverse Rectified Flow steps sculpt the mutated composite person live inside the hologram.
   - **Persistent Gallery Memory (`data/gallery_memory/`)**: Survives reboots and exports standard 3DGS `.ply` files (`S` key) compatible with SuperSplat, Blender, and Nerfstudio.

4. **60 FPS True Anisotropic EWA 3D Gaussian Splatting Renderer**
   - Native ModernGL GLSL shaders implementing exact 3D covariance projection, perspective EWA Jacobian, analytic 2×2 eigendecomposition, GPU back-to-front depth sorting, and Fresnel holographic rim lighting.
   - Supports **4-sided Pepper's Ghost Pyramid** (`pyramid4`), **Single 45° Pepper's Ghost** (`peppers_single`), and **Interactive 3D Orbit Inspector** (`orbit3d`), plus a toggleable **Operator Studio HUD** (`Tab`).

---

## Quick Start

```bash
# Run with live auto-detected cameras (1–3 webcams)
.venv/bin/mirror

# Run with specific cameras and operator HUD visible
.venv/bin/mirror --cameras 0,2 --hud

# Run synthetic gallery visitor simulation (no physical camera needed)
.venv/bin/mirror --demo --hud

# Pretrain / retrain the custom MirrorFlow prior model standalone
.venv/bin/python scripts/train_prior.py --steps 300

# Headless visual render + 3DGS .ply export preview
.venv/bin/python scripts/render_preview.py
```

See [docs/PHYSICAL_SETUP.md](docs/PHYSICAL_SETUP.md) for DIY 4-sided Pepper's Ghost pyramid cutting dimensions, camera mounting diagrams, and gallery calibration controls.

---

## Piece 2: GAZE-TEXT (Eye-Tracked Text Diffusion)

**GAZE-TEXT** fills the entire screen with prose generated in parallel by a real **Masked Discrete Text Diffusion Language Model** (`kuleshov-group/mdlm-owt`, loaded natively via PyTorch SDPA with zero `flash_attn` dependency).

- **Multi-viewer eye tracking (`num_faces=4`)**: MediaPipe Iris landmarks (468–477) + neural eye-look blendshapes + 3D head pose track up to 4 simultaneous viewers (with blink-freezing and `[C]` 4-corner affine screen calibration).
- **Direct In-Transformer Gaze Attention**: Whatever words viewer(s) look at glow warm amber-gold, remain anchored while unattended peripheral text dissolves back into `[MASK]`, and inject an explicit `+beta * gaze_weight` additive attention bias into **every one of MDLM's 12 DiT self-attention blocks** during the next diffusion generation pass.

```bash
# Run with live webcam eye-tracking (Press [C] for 4-corner eye calibration, [Tab] for HUD)
.venv/bin/gaze-text --hud

# Run fullscreen gallery mode
.venv/bin/gaze-text --fullscreen

# Run with mouse-gaze hybrid or simulated gallery readers (no webcam needed)
.venv/bin/gaze-text --demo --mouse --hud

# Render headless preview PNGs of Pass 1 -> Gaze Attention -> Pass 2
.venv/bin/python scripts/render_gaze_preview.py
```

## License

MIRROR and GAZE-TEXT are [MIT licensed](LICENSE) © 2026 Sarthak Shah (matchcase).
The [MediaPipe face mesh](assets/README.md) has its own license. Downloaded
models remain subject to their respective licenses.

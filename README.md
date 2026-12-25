# MIRROR & GAZE-TEXT

Two interactive installations by Sarthak Shah (matchcase).

**MIRROR** projects a floating portrait onto a four-sided Pepper’s Ghost pyramid.
The portrait follows a visitor’s expression, breaks into a cloud of light and
reforms with features drawn from the gallery’s previous visitors.

**GAZE-TEXT** turns reading into editing. Words that hold a reader’s gaze glow
gold and survive the next diffusion pass. The surrounding text changes.

## Install

Use Python 3.11 or 3.12. Run commands from the repository root so the apps
can find the mesh and [configuration](config/default.yaml). For GPU use,
install a [PyTorch build](https://pytorch.org/get-started/locally/) matching
your CUDA driver in the environment before installing the project.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

The interactive apps need a display. MIRROR requires OpenGL 3.3 or newer.
The preview can use CPU inference and a software EGL driver on headless Linux.

## Preview without a camera

### MIRROR

Place an existing MirrorFlow prior at `checkpoints/mirror_prior.pt`. The
repository excludes checkpoints. This render uses four synthetic visitors,
temporary gallery memory and fixed weights. It stops if the prior is missing.

```bash
python scripts/render_preview.py --gif
```

Look in `data/exports/preview/` for the pyramid view, angle sheet, evolution
strip, animated GIF and 3D Gaussian splat PLY. Use `--out` to choose another
directory. On Linux, unset `DISPLAY` to select EGL.

### GAZE-TEXT

The preview simulates two readers and renders three PNGs in
`data/exports/gaze_preview/`. It needs the cached `kuleshov-group/mdlm-owt`
config and weights and the `gpt2` tokenizer. Offline mode prevents downloads.

```bash
HF_HUB_OFFLINE=1 python scripts/render_gaze_preview.py
```

## Interactive demos

The following commands simulate visitors in a window. The MIRROR app trains
a prior on first use if one is missing. It updates the prior and saves gallery
memory even in demo mode. Use the headless preview above for a read-only
checkpoint. GAZE-TEXT may download its model on first use unless
`HF_HUB_OFFLINE=1` is set.

```bash
mirror --demo --mode orbit3d --hud
gaze-text --demo --mouse --hud
```

For a live installation, use `mirror --cameras 0,2 --hud` or
`gaze-text --fullscreen`. The live apps can download MediaPipe assets.
MIRROR also uses Depth Anything V2 unless you pass `--no-depth`.
Obtain visitor consent before capture. Keep gallery memory, calibration,
checkpoints and exports private.

## How the installations work

### MIRROR

- **Capture.** Up to three cameras contribute facial landmarks, segmentation
  and depth. The 468-vertex MediaPipe mesh anchors a 160 × 160 atlas of
  25,600 surface Gaussians surrounded by 2,400 aura Gaussians.
- **Diffusion.** MirrorFlow combines a 64-dimensional identity encoder with a
  cylindrical U-Net. The live system learns from new visitors, stored samples
  and combinations of facial regions. The default live transition uses 24
  reverse steps. The preview uses 16.
- **Projection.** ModernGL renders anisotropic splats in `pyramid4`,
  `peppers_single` or `orbit3d` mode. Press **Tab** for the operator display
  and **S** to export a PLY. See the [physical setup guide](docs/PHYSICAL_SETUP.md)
  for pyramid dimensions, camera placement and calibration.

### GAZE-TEXT

MediaPipe estimates gaze from iris landmarks, eye movements and head pose for
up to four viewers. Press **C** for four-point calibration and **Tab** for the
operator display. The attention field selects whole words to retain, then
biases self-attention in all 12 MDLM transformer blocks during regeneration.
The model uses PyTorch scaled dot product attention.

## Offline checks

```bash
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" pytest -q \
  -k 'not test_engine_absorb_and_animated_reverse_diffusion and not test_mdlm_gaze_attention_bias_shifts_logits_and_diffuses'
```

The excluded tests train a temporary model and use real MDLM weights,
respectively. The MediaPipe integration uses an existing evolution strip
and local face and segmentation models. It skips if any of those are missing.

## License

MIRROR and GAZE-TEXT are [MIT licensed](LICENSE) © 2026 Sarthak Shah (matchcase).
The [MediaPipe face mesh](assets/README.md) has its own license. Downloaded
models remain subject to their respective licenses.

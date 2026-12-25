# MIRROR — Physical 4-Sided Pepper's Ghost Pyramid & Camera Setup Guide

This guide walks through building the simple DIY 4-sided Pepper's Ghost pyramid, placing your **2–3 cameras**, and optically calibrating **MIRROR** in a darkened room or gallery.

---

## 1. The 4-Sided Pepper's Ghost Pyramid Geometry

Any **45° inverted truncated pyramid** made from clear acrylic (2–3 mm cast acrylic, or clear PETG / glass sheets) works directly with MIRROR's `pyramid4` layout.

### Sizing Formula for Your Screen
Let **$S$** be the shorter dimension of your flat horizontal monitor/display (e.g., for a 27" 16:9 monitor, $S \approx 33.6\text{ cm}$; for a 15.6" laptop screen, $S \approx 19.4\text{ cm}$; for a 43" gallery display, $S \approx 53\text{ cm}$):

Cut **4 identical isosceles trapezoids** with:
- **Bottom (narrow apex edge):** $a = 0.14 \times S$
- **Top (wide outer edge):** $b = 0.90 \times S$
- **Slant height (along the acrylic sheet):** $h_{\text{slant}} = \frac{b - a}{2} \times \sqrt{2} \approx 0.537 \times S$
- **Resulting vertical pyramid height:** $H = \frac{b - a}{2} \approx 0.38 \times S$

*(Example for a 34 cm screen height: narrow apex $a = 4.8\text{ cm}$, wide base $b = 30.6\text{ cm}$, slant height $h_{\text{slant}} = 18.2\text{ cm}$, vertical height $H = 12.9\text{ cm}$.)*

Join the 4 trapezoids cleanly at the edges with clear optical tape or acrylic solvent cement so each wall sits at **45°** to the screen.

### Two Mounting Orientations (Both Supported Live!)
1. **Screen BELOW inverted pyramid (`invert_pyramid: false`, default):**
   - Lay your monitor flat facing **UP**, rest the narrow pyramid tip on the center of the screen, and surround the sides with a matte black skirt/bezel so stray room light stays off the glass.
   - Heads point **outward** on the monitor so they reflect upright at the top of the floating illusion.
2. **Screen ABOVE upright pyramid (`invert_pyramid: true` — press `I` live):**
   - Mount the monitor facing **DOWN** inside a black gallery plinth ceiling above an upright pyramid resting on a matte black stage floor.
   - Heads point **inward** toward the center gap on the monitor.

---

## 2. Placing Your 2 or 3 Cameras Inside the Installation

MIRROR is **self-calibrating** — it solves each camera's 3D angle from the viewer's face automatically, so you do **not** need checkerboard calibration!

### Recommended 3-Camera Placement (Best 360° Fidelity)
Conceal tiny USB webcam modules along the **front black frame rim** just beneath/around the pyramid viewing window (facing outward toward the standing viewer):
- **Camera 0 (Center-Front):** `0°` directly facing the primary viewing side at chest-to-eye angle.
- **Camera 1 (Left Oblique):** `-35° to -50°` to the left of the viewer (captures left ear, cheek contour, and hair depth).
- **Camera 2 (Right Oblique):** `+35° to +50°` to the right of the viewer (captures right ear, cheek contour, and hair depth).

### Recommended 2-Camera Placement
- Place **Camera 0 at `-30°` (left-front)** and **Camera 1 at `+30°` (right-front)** aimed at where the viewer's head naturally stands when peering into the pyramid. Both cameras see the eyes/nose for exact alignment while together spanning ~150° around the head!

### Gallery Lighting Tips (Huge Impact on Visual Quality!)
- **Inside the hologram chamber:** Matte black felt / velvet / duvetyn everywhere. Any stray light kills Pepper's Ghost contrast.
- **On the viewer's face:** Place a subtle, soft warm-white LED strip or small gallery spotlight angled softly onto the viewer's face (not shining onto the acrylic!). Good diffuse face lighting makes the captured 3D Gaussians look razor-sharp and luminous.

---

## 3. Live Optical Calibration Controls

Launch MIRROR on your gallery display:
```bash
.venv/bin/mirror --fullscreen
```
Or explicitly specify your 2–3 camera indices:
```bash
.venv/bin/mirror --cameras 0,2,4 --fullscreen
```

Adjust live while peering into the physical pyramid:
| Key | Action |
|-----|--------|
| `Tab` | Toggle Operator Studio HUD (live cameras, UV-Gaussian atlas, memory filmstrip) |
| `M` | Cycle layout: `pyramid4` -> `peppers_single` -> `orbit3d` |
| `F` | Toggle horizontal optical mirror flip (keep ON for 45° glass reflection) |
| `I` | Toggle `invert_pyramid` (screen below vs. screen above) |
| `[` / `]` | Shrink / expand center black apex dead-zone (`center_gap`) |
| `-` / `=` | Shrink / enlarge hologram figure scale (`view_scale`) |
| `,` / `.` | Decrease / increase hologram luminance (`brightness`) |
| `Space` | Manually scan & diffuse current viewer immediately (or summon synthetic visitor in `--demo`) |
| `S` | Export current collective ghost as standard 3DGS `.ply` + PNG snapshot (`data/exports/`) |
| `Ctrl+S` | Save current optical calibration permanently to `config/default.yaml` |
| `R` | Reset gallery memory back to Archetype-0 |
| `F11` | Toggle fullscreen |
| `Esc` | Quit cleanly |

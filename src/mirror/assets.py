"""Asset management and automatic download of MediaPipe canonical models."""

from __future__ import annotations

from pathlib import Path
import urllib.request


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ASSET_URLS = {
    "canonical_face_model": (
        PROJECT_ROOT / "assets" / "canonical_face_model.obj",
        "https://raw.githubusercontent.com/google-ai-edge/mediapipe/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj",
    ),
    "face_landmarker": (
        PROJECT_ROOT / "assets" / "models" / "face_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
    ),
    "selfie_segmenter": (
        PROJECT_ROOT / "assets" / "models" / "selfie_multiclass_256x256.tflite",
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
    ),
}


def ensure_asset(name: str) -> Path:
    """Return local path to named asset, downloading it if not present."""
    if name not in ASSET_URLS:
        raise KeyError(f"Unknown asset: {name}")
    path, url = ASSET_URLS[name]
    if path.exists() and path.stat().st_size > 1024:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    print(f"[mirror.assets] Downloading {name} -> {path} ...")
    urllib.request.urlretrieve(url, tmp_path)
    tmp_path.replace(path)
    return path


def ensure_all_assets() -> dict[str, Path]:
    return {k: ensure_asset(k) for k in ASSET_URLS}

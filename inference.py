"""OppaiOracle inference helpers — port of HF Space app.py.

Module-level caches keyed by (variant, resolved_device). ComfyUI builds a
fresh node instance per graph run, so per-instance caching is useless here.
"""
from __future__ import annotations

import json
import os
import sys
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

try:
    import folder_paths  # available inside ComfyUI runtime
    _MODELS_ROOT = os.path.join(folder_paths.models_dir, "onnx", "oppai_oracle")
except ImportError:
    _MODELS_ROOT = os.path.join(os.path.dirname(__file__), "models", "oppai_oracle")

HF_REPO_ID = "Grio43/OppaiOracle"
PAD_COLOR = (114, 114, 114)

VARIANTS: dict[str, dict] = {
    "V1": {"subdir": "V1_onnx", "image_size": 320},
    "V1.1": {"subdir": "V1.1_onnx", "image_size": 448},
}


@dataclass
class Model:
    session: ort.InferenceSession
    index_to_tag: list[str]
    image_size: int
    input_names: set[str]
    primary_input: str


_cache: dict[tuple[str, str], Model] = {}
_cache_lock = threading.Lock()
# Variants whose Auto attempt at CUDA has failed; subsequent Auto calls skip
# CUDA entirely so we don't re-pay the heavy ORT session build each prediction.
_auto_cuda_failed: set[str] = set()
_SPECIAL_TOKENS = ("<PAD>", "<UNK>")


def _ensure_files(variant: str) -> str:
    subdir = VARIANTS[variant]["subdir"]
    local_dir = os.path.join(_MODELS_ROOT, subdir)
    needed = ("model.onnx", "vocabulary.json")
    if all(os.path.exists(os.path.join(local_dir, n)) for n in needed):
        return local_dir
    os.makedirs(_MODELS_ROOT, exist_ok=True)
    from huggingface_hub import snapshot_download
    snapshot_download(
        repo_id=HF_REPO_ID,
        allow_patterns=[f"{subdir}/*"],
        local_dir=_MODELS_ROOT,
    )
    return local_dir


def _make_session(onnx_path: str, providers: list[str]) -> ort.InferenceSession:
    last_err: Optional[Exception] = None
    cpu_threads = min(os.cpu_count() or 1, 8)
    # ORT_ENABLE_ALL crashes on the bool padding_mask's MemcpyToHost.
    for level in (ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
                  ort.GraphOptimizationLevel.ORT_DISABLE_ALL):
        so = ort.SessionOptions()
        so.graph_optimization_level = level
        so.intra_op_num_threads = cpu_threads
        try:
            return ort.InferenceSession(onnx_path, so, providers=providers)
        except Exception as e:
            print(f"[oppai-oracle] InferenceSession failed at "
                  f"opt_level={level!r} providers={providers}: {e!r}",
                  file=sys.stderr)
            last_err = e
    raise RuntimeError(f"failed to create ORT session: {last_err}")


def _resolve_providers(device: str, variant: str) -> tuple[str, list[str]]:
    if device not in ("Auto", "CPU", "CUDA"):
        raise ValueError(
            f"device must be one of 'Auto', 'CPU', 'CUDA'; got {device!r}"
        )
    available = ort.get_available_providers()
    if device == "CPU":
        return "CPU", ["CPUExecutionProvider"]
    if device == "CUDA":
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError(
                f"device='CUDA' but CUDAExecutionProvider not available; "
                f"ort.get_available_providers()={available}"
            )
        return "CUDA", ["CUDAExecutionProvider", "CPUExecutionProvider"]
    # Auto
    if ("CUDAExecutionProvider" in available
            and variant not in _auto_cuda_failed):
        return "CUDA", ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return "CPU", ["CPUExecutionProvider"]


def load(variant: str, device: str = "Auto") -> Model:
    if variant not in VARIANTS:
        raise ValueError(f"unknown OppaiOracle variant: {variant!r}")
    with _cache_lock:
        # Resolve inside the lock so updates to _auto_cuda_failed are visible
        # to threads that were waiting on the lock.
        resolved, providers = _resolve_providers(device, variant)
        key = (variant, resolved)
        cached = _cache.get(key)
        if cached is not None:
            # Defensive re-check for explicit CUDA: a cached session may have
            # been stored under "CUDA" key but ended up CPU-only via ORT's
            # internal fallback.
            if (device == "CUDA"
                    and "CUDAExecutionProvider" not in cached.session.get_providers()):
                raise RuntimeError(
                    f"cached session for {key} unexpectedly lacks CUDA EP: "
                    f"{cached.session.get_providers()}"
                )
            return cached

        local_dir = _ensure_files(variant)
        with open(os.path.join(local_dir, "vocabulary.json"), encoding="utf-8") as f:
            vocab = json.load(f)
        tag_to_index: dict[str, int] = vocab["tag_to_index"]
        index_to_tag = [""] * (max(int(i) for i in tag_to_index.values()) + 1)
        for name, idx in tag_to_index.items():
            index_to_tag[int(idx)] = name
        onnx_path = os.path.join(local_dir, "model.onnx")

        def _fallback_to_cpu(reason: str):
            print(f"[oppai-oracle] Auto falling back to CPU ({reason})",
                  file=sys.stderr)
            _auto_cuda_failed.add(variant)
            cpu_resolved = "CPU"
            cpu_providers = ["CPUExecutionProvider"]
            cached_cpu = _cache.get((variant, cpu_resolved))
            if cached_cpu is not None:
                return cpu_resolved, cpu_providers, cached_cpu.session
            sess = _make_session(onnx_path, cpu_providers)
            return cpu_resolved, cpu_providers, sess

        try:
            session = _make_session(onnx_path, providers)
        except Exception:
            if device == "Auto" and "CUDAExecutionProvider" in providers:
                resolved, providers, session = _fallback_to_cpu("CUDA build failed")
                key = (variant, resolved)
                cached_after = _cache.get(key)
                if cached_after is not None:
                    return cached_after
            else:
                raise

        # Always verify post-construction; ORT can silently land on a CPU-only
        # session even when CUDA was requested.
        actual = session.get_providers()
        if resolved == "CUDA" and "CUDAExecutionProvider" not in actual:
            if device == "Auto":
                resolved, providers, session = _fallback_to_cpu(
                    f"session.get_providers()={actual} lacks CUDA EP"
                )
                key = (variant, resolved)
                cached_after = _cache.get(key)
                if cached_after is not None:
                    return cached_after
            else:
                raise RuntimeError(
                    f"device='CUDA' but session.get_providers()={actual}; "
                    "CUDA EP failed to initialize at runtime"
                )

        names = {i.name for i in session.get_inputs()}
        primary = ("pixel_values" if "pixel_values" in names
                   else session.get_inputs()[0].name)
        m = Model(
            session=session,
            index_to_tag=index_to_tag,
            image_size=VARIANTS[variant]["image_size"],
            input_names=names,
            primary_input=primary,
        )
        _cache[key] = m
        return m


def preprocess(image: Image.Image, size: int
               ) -> tuple[np.ndarray, np.ndarray, bool]:
    """EXIF transpose → composite alpha onto pad color → letterbox → normalize.

    Returns (pixel_values (1,3,H,W) float32, padding_mask (1,H,W) bool,
    composited). Mask is True where padded, False where image content sits.
    """
    image = ImageOps.exif_transpose(image)
    # Paletted images can also carry transparency — match app.py's check.
    composited = image.mode in ("RGBA", "LA") or "transparency" in image.info
    if composited:
        rgba = image.convert("RGBA")
        bg = Image.new("RGB", rgba.size, PAD_COLOR)
        bg.paste(rgba.convert("RGB"), mask=rgba.getchannel("A"))
        image = bg
    elif image.mode != "RGB":
        image = image.convert("RGB")
    w, h = image.size
    scale = min(size / w, size / h, 1.0)  # never upscale
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = image.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), PAD_COLOR)
    off_x = (size - new_w) // 2
    off_y = (size - new_h) // 2
    canvas.paste(resized, (off_x, off_y))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5  # → [-1, 1]
    pixel_values = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)
    mask = np.ones((size, size), dtype=bool)
    mask[off_y:off_y + new_h, off_x:off_x + new_w] = False
    return pixel_values, mask[None, ...], composited


def predict(image: Image.Image, variant: str, threshold: float,
            exclude: set[str], device: str = "Auto"
            ) -> tuple[str, str, dict[str, float]]:
    m = load(variant, device)
    pixel_values, padding_mask, composited = preprocess(image, m.image_size)
    feeds: dict[str, np.ndarray] = {m.primary_input: pixel_values}
    if "padding_mask" in m.input_names:
        feeds["padding_mask"] = padding_mask
    probs = m.session.run(None, feeds)[0][0]  # already sigmoid-applied

    if composited:
        exclude = exclude | {"gray_background"}

    order = np.argsort(probs)[::-1]
    label_dict: dict[str, float] = {}
    tag_order: list[str] = []
    rating = ""
    rating_score = -1.0
    for raw_idx in order:
        idx = int(raw_idx)
        score = float(probs[idx])
        if score < threshold:
            break
        name = m.index_to_tag[idx]
        if not name or name in _SPECIAL_TOKENS:
            continue
        if name in exclude:
            continue
        # `rating:*` is routed to the separate `rating` output, NOT to the
        # tag CSV. The suffix (`name.split(":", 1)[1]`) depends on the
        # checkpoint's vocabulary.
        if name.startswith("rating:"):
            if score > rating_score:
                rating = name.split(":", 1)[1]
                rating_score = score
            continue
        label_dict[name] = score
        tag_order.append(name)
    tags_csv = ", ".join(tag_order)
    return tags_csv, rating, label_dict

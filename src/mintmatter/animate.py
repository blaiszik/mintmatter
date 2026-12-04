"""Flicker-free rotating 3D molecule & crystal animations (GIF, WebP, APNG, MP4, WebM, HTML).

Why naive rotating-molecule GIFs look off-color and flicker:
1. **Per-frame camera/depth/shadow normalization:** Recomputing the 2D bounding box, depth-fog
   Z-span, SSAO scale, and shadow frustum per angle makes scale breathe and atom brightness
   pulse as an anisotropic molecule rotates. Fixed here via ``fixed_bounds=True`` in
   :func:`mintmatter._render3d.render_structure_3d`.
2. **Per-frame 256-color GIF palette quantization:** Quantizing each frame independently
   creates a slightly different 256-color table per frame, causing identical atoms to drift
   and flicker between adjacent palette entries. Fixed here via a **two-pass locked global
   palette** (stratified multi-frame Median-Cut with background & primary colors preserved)
   plus optional screen-space deterministic Bayer ordered dithering (masked off on the flat
   background so solid paper/dark backgrounds stay 100% grain-free).
3. **Seam duplication & GIF centisecond drift:** Loops use ``endpoint=False`` angles and
   Bresenham centisecond timing (10 ms GIF ticks) for smooth constant angular velocity.

For true 24-bit color without GIF's 256-color limit, save as ``.webp`` (animated WebP,
built into Pillow), ``.apng`` (lossless 24-bit APNG, built into Pillow), ``.html``
(interactive drag-to-spin turntable), or ``.mp4`` / ``.webm`` (via ``ffmpeg`` when present).
"""

from __future__ import annotations

import base64
import io
import math
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from matplotlib.colors import to_rgb
from PIL import Image

from ._core import fail
from ._geometry import complete_boundary, find_polyhedra, guess_bonds, supercell
from ._render3d import (
    ALL_RENDER_STYLES,
    INK_STYLES,
    RenderStyle,
    display_radii,
    render_structure_3d,
)
from .io.datasets import Structure
from .structures import (
    _cell_edges,
    _config_matter_pref,
    _expand_structure,
    _hull_faces,
    _tag_colour,
)

__all__ = [
    "ANIMATION_FORMATS",
    "AnimationResult",
    "animate_structure",
    "build_global_palette",
    "measure_animation_flicker",
    "save_animation",
]

AnimationFormat = Literal["gif", "webp", "apng", "mp4", "webm", "html"]
PaletteMode = Literal["global", "per_frame"]
DitherMode = Literal["none", "bayer", "floyd_steinberg"]

ANIMATION_FORMATS: tuple[str, ...] = ("gif", "webp", "apng", "mp4", "webm", "html")

# 4x4 normalized Bayer ordered dither matrix in [-0.5, +0.5) for flicker-free gradient dithering.
_BAYER4: np.ndarray = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    / 16.0
    - 0.5
)


@dataclass(frozen=True)
class AnimationResult:
    """Metadata and frames returned by :func:`animate_structure` / :func:`save_animation`."""

    path: Path | None
    format: str
    n_frames: int
    fps: int
    size_px: tuple[int, int]
    render_style: str
    palette_mode: str
    dither: str
    size_bytes: int
    frames: tuple[np.ndarray, ...]


def _config_anim_pref(key: str, fallback: Any) -> Any:
    try:
        from mintfig.config import get_preference

        val = get_preference(f"animation.{key}")
        return fallback if val is None else val
    except (ImportError, OSError, ValueError):
        return fallback


def _gif_centisecond_durations(n_frames: int, fps: int) -> list[int]:
    """Distribute exact target frame durations onto GIF's 10 ms centisecond ticks via error diffusion."""
    if n_frames <= 0:
        return []
    ideal_cs = 100.0 / max(1, int(fps))
    durations_ms: list[int] = []
    acc = 0.0
    for _ in range(n_frames):
        acc += ideal_cs
        cs = max(2, round(acc))  # >= 20 ms (browser GIF minimum before throttling)
        acc -= cs
        durations_ms.append(cs * 10)
    return durations_ms


def build_global_palette(
    frames: Sequence[np.ndarray],
    *,
    bg_rgb: tuple[int, int, int] | None = None,
    max_colors: int = 256,
    sample_frames: int = 24,
) -> Image.Image:
    """Build ONE optimal shared 256-color PIL palette image across all animation frames.

    Samples up to ``sample_frames`` evenly spaced frames across the full loop, isolates
    foreground pixels (so large flat backgrounds never waste palette slots), and runs
    Median-Cut quantization (far more hue-accurate than FASTOCTREE). When ``bg_rgb`` is
    provided, slot 0 is pinned to the exact background RGB so solid backgrounds never
    drift by even 1/255.
    """
    if not frames:
        raise ValueError("build_global_palette requires at least one RGB frame.")
    n = len(frames)
    idxs = np.unique(np.linspace(0, n - 1, min(n, max(1, sample_frames)), dtype=int))

    # Collect stratified foreground pixels so background never starves subtle atom shading.
    fg_chunks: list[np.ndarray] = []
    bg_arr = np.array(bg_rgb, dtype=np.int16) if bg_rgb is not None else None
    for idx in idxs:
        arr = np.asarray(frames[int(idx)], dtype=np.uint8)
        h, w = arr.shape[:2]
        stride = max(1, math.ceil(math.sqrt((h * w) / 48_000.0)))
        sub = arr[::stride, ::stride, :3]
        if bg_arr is not None:
            fg_mask = np.any(np.abs(sub.astype(np.int16) - bg_arr[None, None, :]) > 2, axis=-1)
            pts = sub[fg_mask]
            if len(pts) > 0:
                fg_chunks.append(pts)
        else:
            fg_chunks.append(sub.reshape(-1, 3))

    if fg_chunks:
        all_px = np.concatenate(fg_chunks, axis=0)
        if len(all_px) > 160_000:
            step = max(1, len(all_px) // 160_000)
            all_px = all_px[::step]
        side = max(1, int(math.sqrt(len(all_px))))
        comp_im = Image.fromarray(all_px[: side * side].reshape(side, side, 3), mode="RGB")
    else:
        comp_im = Image.fromarray(np.asarray(frames[0], dtype=np.uint8), mode="RGB")

    n_quant = max(2, min(max_colors, 256) - (1 if bg_rgb is not None else 0))
    pal_im = comp_im.quantize(colors=n_quant, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)

    raw_pal = list(pal_im.getpalette() or [])
    raw_pal.extend([0] * max(0, 768 - len(raw_pal)))
    if bg_rgb is not None:
        # Pin slot 0 to exact bg_rgb and shift remaining entries by 1 slot.
        pinned = [int(bg_rgb[0]), int(bg_rgb[1]), int(bg_rgb[2])] + raw_pal[: 255 * 3]
    else:
        pinned = raw_pal[:768]
    master = Image.new("P", (1, 1))
    master.putpalette(pinned)
    return master


def _exact_map_to_palette(
    arr_rgb: np.ndarray,
    pal_f32: np.ndarray,
    *,
    bg_rgb: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """Exact perceptual-weighted nearest-color lookup into a 256-entry RGB palette.

    Avoids Pillow's lossy 5-bit ``Image.quantize(palette=...)`` hash lookup, which drops
    the bottom 3 RGB bits and visibly shifts subtle publication/element hues.
    """
    h, w = arr_rgb.shape[:2]
    idx_out = np.zeros((h * w,), dtype=np.uint8)
    flat = arr_rgb.reshape(-1, 3)

    if bg_rgb is not None:
        bg_u8 = np.array(bg_rgb, dtype=np.uint8)
        is_bg = np.all(flat == bg_u8[None, :], axis=1)
        fg_pos = np.nonzero(~is_bg)[0]
    else:
        fg_pos = np.arange(len(flat), dtype=np.int64)

    if len(fg_pos) == 0:
        return idx_out.reshape(h, w)

    # Deduplicate foreground RGB triplets before nearest-neighbor search (5x-20x faster!).
    fg_rgb = flat[fg_pos]
    packed = (
        (fg_rgb[:, 0].astype(np.uint32) << 16)
        | (fg_rgb[:, 1].astype(np.uint32) << 8)
        | fg_rgb[:, 2].astype(np.uint32)
    )
    uniq_packed, inv = np.unique(packed, return_inverse=True)
    uniq_rgb = np.stack(
        [
            ((uniq_packed >> 16) & 0xFF).astype(np.float32),
            ((uniq_packed >> 8) & 0xFF).astype(np.float32),
            (uniq_packed & 0xFF).astype(np.float32),
        ],
        axis=1,
    )
    # Perceptual Rec.709-inspired channel weights (R=0.30, G=0.59, B=0.11 -> scaled 2, 4, 1)
    weights = np.array([2.0, 4.0, 1.0], dtype=np.float32)
    pal_w = pal_f32 * np.sqrt(weights)[None, :]
    pal_norm2 = np.sum(pal_w * pal_w, axis=1)  # (256,)

    uniq_idx = np.empty(len(uniq_rgb), dtype=np.uint8)
    u_w = uniq_rgb * np.sqrt(weights)[None, :]
    for start in range(0, len(u_w), 4096):
        chunk = u_w[start : start + 4096]
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b (fast BLAS matmul!)
        d2 = pal_norm2[None, :] - 2.0 * (chunk @ pal_w.T)
        uniq_idx[start : start + 4096] = np.argmin(d2, axis=1).astype(np.uint8)

    idx_out[fg_pos] = uniq_idx[inv]
    return idx_out.reshape(h, w)


def _quantize_frame_locked(
    frame_rgb: np.ndarray,
    master_palette: Image.Image,
    *,
    dither: DitherMode = "bayer",
    bg_rgb: tuple[int, int, int] | None = None,
    bayer_strength: float = 5.0,
    _pal_cache: tuple[list[int], np.ndarray] | None = None,
) -> Image.Image:
    """Map one 24-bit RGB frame onto a locked global palette with exact color fidelity."""
    arr = np.asarray(frame_rgb, dtype=np.uint8)
    if dither == "floyd_steinberg":
        return Image.fromarray(arr, mode="RGB").quantize(
            palette=master_palette,
            dither=Image.Dither.FLOYDSTEINBERG,
        )

    if _pal_cache is not None:
        raw_pal, pal_f32 = _pal_cache
    else:
        raw_pal = list(master_palette.getpalette() or [])
        raw_pal.extend([0] * max(0, 768 - len(raw_pal)))
        pal_f32 = np.array(raw_pal[:768], dtype=np.float32).reshape(256, 3)

    if dither == "bayer":
        h, w = arr.shape[:2]
        b_tile = np.tile(_BAYER4, (h // 4 + 1, w // 4 + 1))[:h, :w]
        # Mask dither OFF on solid background pixels so paper/dark grounds stay 100% grain-free!
        work = arr.astype(np.float32)
        if bg_rgb is not None:
            bg_arr = np.array(bg_rgb, dtype=np.int16)
            is_bg = np.all(np.abs(arr.astype(np.int16) - bg_arr[None, None, :]) <= 1, axis=-1)
            mask = (~is_bg).astype(np.float32)
        else:
            mask = np.ones((h, w), dtype=np.float32)
        work += (b_tile * mask * float(bayer_strength))[..., None]
        work_u8 = np.clip(work + 0.5, 0.0, 255.0).astype(np.uint8)
        idx_map = _exact_map_to_palette(work_u8, pal_f32, bg_rgb=bg_rgb)
    else:
        idx_map = _exact_map_to_palette(arr, pal_f32, bg_rgb=bg_rgb)

    out_im = Image.fromarray(idx_map, mode="P")
    out_im.putpalette(raw_pal[:768])
    return out_im


def _encode_gif(
    frames: Sequence[np.ndarray],
    out_path: Path,
    *,
    fps: int,
    palette_mode: PaletteMode,
    dither: DitherMode,
    bg_rgb: tuple[int, int, int] | None,
    loop: int = 0,
) -> None:
    durations = _gif_centisecond_durations(len(frames), fps)
    if palette_mode == "global":
        master = build_global_palette(frames, bg_rgb=bg_rgb)
        raw_pal = list(master.getpalette() or [])
        raw_pal.extend([0] * max(0, 768 - len(raw_pal)))
        pal_f32 = np.array(raw_pal[:768], dtype=np.float32).reshape(256, 3)
        qframes = [
            _quantize_frame_locked(
                f, master, dither=dither, bg_rgb=bg_rgb, _pal_cache=(raw_pal, pal_f32),
            )
            for f in frames
        ]
        # Pass explicit global palette + optimize=False so Pillow writes ONE single Global
        # Color Table with ZERO per-frame Local Color Table drift.
        qframes[0].save(
            out_path,
            format="GIF",
            save_all=True,
            append_images=qframes[1:],
            palette=raw_pal[:768],
            duration=durations,
            loop=loop,
            disposal=2,
            optimize=False,
        )
    else:
        pil_dither = Image.Dither.FLOYDSTEINBERG if dither == "floyd_steinberg" else Image.Dither.NONE
        qframes = [
            Image.fromarray(np.asarray(f, dtype=np.uint8), mode="RGB").quantize(
                colors=256, method=Image.Quantize.MEDIANCUT, dither=pil_dither,
            )
            for f in frames
        ]
        qframes[0].save(
            out_path,
            format="GIF",
            save_all=True,
            append_images=qframes[1:],
            duration=durations,
            loop=loop,
            disposal=2,
            optimize=False,
        )


def _encode_webp(
    frames: Sequence[np.ndarray],
    out_path: Path,
    *,
    fps: int,
    lossless: bool = False,
    quality: int = 92,
    loop: int = 0,
) -> None:
    pil_frames = [Image.fromarray(np.asarray(f, dtype=np.uint8), mode="RGB") for f in frames]
    duration_ms = max(10, round(1000.0 / max(1, int(fps))))
    pil_frames[0].save(
        out_path,
        format="WEBP",
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=loop,
        lossless=lossless,
        quality=int(quality),
        method=4,
    )


def _encode_apng(
    frames: Sequence[np.ndarray],
    out_path: Path,
    *,
    fps: int,
    loop: int = 0,
) -> None:
    pil_frames = [Image.fromarray(np.asarray(f, dtype=np.uint8), mode="RGB") for f in frames]
    duration_ms = max(10, round(1000.0 / max(1, int(fps))))
    pil_frames[0].save(
        out_path,
        format="PNG",
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=loop,
        optimize=True,
    )


def _encode_ffmpeg(
    frames: Sequence[np.ndarray],
    out_path: Path,
    *,
    fmt: Literal["mp4", "webm"],
    fps: int,
    crf: int = 18,
) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        fail(
            f"Saving .{fmt} requires ffmpeg on PATH, which was not found.",
            "Install ffmpeg (e.g. `brew install ffmpeg`), or save as true-color `.webp`, `.apng`, `.html`, or flicker-free `.gif`.",
            rule="matter_ffmpeg_missing",
        )
    h, w = frames[0].shape[:2]
    # H.264 / VP9 yuv420p requires even dimensions; pad by 1 px if odd.
    pad_w = w + (w % 2)
    pad_h = h + (h % 2)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{pad_w}x{pad_h}",
        "-r", str(int(fps)),
        "-i", "-",
    ]
    if fmt == "mp4":
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(int(crf)), "-movflags", "+faststart"]
    else:
        cmd += ["-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", "-crf", str(int(crf)), "-b:v", "0"]
    cmd.append(str(out_path))

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for f in frames:
            arr = np.asarray(f, dtype=np.uint8)
            if pad_w != w or pad_h != h:
                padded = np.broadcast_to(arr[0:1, 0:1, :], (pad_h, pad_w, 3)).copy()
                padded[:h, :w, :] = arr
                arr = padded
            proc.stdin.write(arr.tobytes())
        proc.stdin.close()
        _, err = proc.communicate(timeout=120)
    except Exception:
        proc.kill()
        raise
    if proc.returncode != 0:
        msg = err.decode("utf-8", "replace").strip().splitlines()[-1:] or ["ffmpeg failed"]
        fail(f"ffmpeg failed to encode {out_path.name}: {msg[0]}", "Try `.webp`, `.apng`, or `.gif`.")


def _encode_html_turntable(
    frames: Sequence[np.ndarray],
    out_path: Path,
    *,
    fps: int,
    title: str = "mintmatter 3D Turntable",
    bg_hex: str = "#FDFCF9",
) -> None:
    """Write a self-contained, zero-dependency 24-bit interactive HTML5 turntable viewer."""
    data_uris: list[str] = []
    for f in frames:
        buf = io.BytesIO()
        Image.fromarray(np.asarray(f, dtype=np.uint8), mode="RGB").save(buf, format="WEBP", quality=92, method=4)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        data_uris.append(f"data:image/webp;base64,{b64}")

    h, w = frames[0].shape[:2]
    safe_title = title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    frames_js = ",".join(f'"{u}"' for u in data_uris)
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{safe_title}</title>
<style>
  body {{ margin:0; background:{bg_hex}; color:#141619; font-family:system-ui,-apple-system,sans-serif; display:grid; place-items:center; min-height:100vh; }}
  .wrap {{ display:flex; flex-direction:column; align-items:center; gap:10px; padding:18px; }}
  .stage {{ position:relative; cursor:grab; user-select:none; border:1px solid rgba(20,22,25,0.14); border-radius:6px; overflow:hidden; background:{bg_hex}; }}
  .stage:active {{ cursor:grabbing; }}
  img {{ display:block; width:{min(w, 640)}px; height:auto; pointer-events:none; }}
  .controls {{ display:flex; align-items:center; gap:12px; font-size:13px; }}
  button {{ border:1px solid #141619; background:transparent; color:#141619; padding:4px 12px; border-radius:4px; cursor:pointer; font-weight:600; }}
  input[type=range] {{ width:220px; accent-color:#141619; }}
</style>
</head>
<body>
<div class="wrap">
  <div style="font-weight:600;font-size:15px;">{safe_title}</div>
  <div class="stage" id="stage"><img id="view" width="{w}" height="{h}" alt="{safe_title}" /></div>
  <div class="controls">
    <button id="toggle">Pause</button>
    <input id="scrub" type="range" min="0" max="{len(frames) - 1}" value="0" />
    <span id="angle">0°</span>
  </div>
</div>
<script>
const FRAMES = [{frames_js}];
const FPS = {int(fps)};
const img = document.getElementById('view');
const scrub = document.getElementById('scrub');
const angle = document.getElementById('angle');
const toggle = document.getElementById('toggle');
const stage = document.getElementById('stage');
let idx = 0, playing = true, lastTs = 0, dragX = null;
function show(i) {{
  idx = ((i % FRAMES.length) + FRAMES.length) % FRAMES.length;
  img.src = FRAMES[idx];
  scrub.value = String(idx);
  angle.textContent = Math.round((idx / FRAMES.length) * 360) + '°';
}}
function tick(ts) {{
  if (playing && ts - lastTs >= 1000 / FPS) {{ show(idx + 1); lastTs = ts; }}
  requestAnimationFrame(tick);
}}
toggle.onclick = () => {{ playing = !playing; toggle.textContent = playing ? 'Pause' : 'Play'; }};
scrub.oninput = (e) => {{ playing = false; toggle.textContent = 'Play'; show(Number(e.target.value)); }};
stage.onpointerdown = (e) => {{ dragX = e.clientX; playing = false; toggle.textContent = 'Play'; stage.setPointerCapture(e.pointerId); }};
stage.onpointermove = (e) => {{
  if (dragX === null) return;
  const dx = e.clientX - dragX;
  if (Math.abs(dx) >= 4) {{ show(idx + Math.round(dx / 4)); dragX = e.clientX; }}
}};
stage.onpointerup = () => {{ dragX = null; }};
show(0);
requestAnimationFrame(tick);
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")


def save_animation(
    frames: Sequence[np.ndarray],
    out: str | Path,
    *,
    fps: int | None = None,
    format: AnimationFormat | None = None,
    palette_mode: PaletteMode | None = None,
    dither: DitherMode | None = None,
    bg_hex: str | None = None,
    lossless: bool = False,
    quality: int = 92,
    crf: int = 18,
    loop: int = 0,
    title: str = "mintmatter 3D Turntable",
    render_style: str = "custom",
) -> AnimationResult:
    """Save a sequence of RGB uint8 frames as flicker-free GIF, WebP, APNG, MP4, WebM, or HTML."""
    if not frames:
        fail("save_animation requires at least one RGB frame.", "Generate frames first or call animate_structure(...).")
    out_path = Path(out)
    ext = out_path.suffix.lower().lstrip(".")
    fmt_raw = format or (ext if ext in ANIMATION_FORMATS else None) or ("apng" if ext == "png" else None) or str(_config_anim_pref("format", "webp"))
    fmt = fmt_raw.lower()
    if fmt not in ANIMATION_FORMATS:
        fail(f"Unsupported animation format {fmt!r}.", f"Use one of: {', '.join(ANIMATION_FORMATS)}.")

    eff_fps = int(fps if fps is not None else _config_anim_pref("fps", 25))
    eff_pal: PaletteMode = (palette_mode if palette_mode is not None else _config_anim_pref("palette_mode", "global"))  # type: ignore[assignment]
    if dither is not None:
        eff_dither: DitherMode = dither
    else:
        cfg_dither = _config_anim_pref("dither", None)
        if cfg_dither is not None:
            eff_dither = cfg_dither
        else:
            eff_dither = "none" if render_style in INK_STYLES else "bayer"

    bg_rgb_u8: tuple[int, int, int] | None = None
    if bg_hex is not None:
        r, g, b = to_rgb(bg_hex)
        bg_rgb_u8 = (round(r * 255), round(g * 255), round(b * 255))
    else:
        # Infer corner pixel as background if all 4 corners agree
        f0 = np.asarray(frames[0], dtype=np.uint8)
        corners = [tuple(int(c) for c in f0[y, x, :3]) for y, x in ((0, 0), (0, -1), (-1, 0), (-1, -1))]
        if len(set(corners)) == 1:
            bg_rgb_u8 = corners[0]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "gif":
        _encode_gif(frames, out_path, fps=eff_fps, palette_mode=eff_pal, dither=eff_dither, bg_rgb=bg_rgb_u8, loop=loop)
    elif fmt == "webp":
        _encode_webp(frames, out_path, fps=eff_fps, lossless=lossless, quality=quality, loop=loop)
    elif fmt == "apng":
        _encode_apng(frames, out_path, fps=eff_fps, loop=loop)
    elif fmt in ("mp4", "webm"):
        _encode_ffmpeg(frames, out_path, fmt=fmt, fps=eff_fps, crf=crf)  # type: ignore[arg-type]
    elif fmt == "html":
        _encode_html_turntable(frames, out_path, fps=eff_fps, title=title, bg_hex=bg_hex or "#FDFCF9")

    h, w = frames[0].shape[:2]
    res = AnimationResult(
        path=out_path,
        format=fmt,
        n_frames=len(frames),
        fps=eff_fps,
        size_px=(int(w), int(h)),
        render_style=render_style,
        palette_mode=eff_pal if fmt == "gif" else "truecolor",
        dither=eff_dither if fmt == "gif" else "none",
        size_bytes=out_path.stat().st_size,
        frames=tuple(np.asarray(f, dtype=np.uint8) for f in frames),
    )
    try:
        from mintfig.memory import record as _record_memory

        _record_memory(
            out_path,
            kind="animation",
            takeaway=title,
            style=render_style,
            panel_kinds=("matter.animation",),
            config={
                "render_style": render_style,
                "fps": eff_fps,
                "frames": len(frames),
                "size_px": [int(w), int(h)],
                "palette_mode": res.palette_mode,
                "dither": res.dither,
            },
        )
    except (ImportError, OSError, ValueError):
        pass
    return res


def animate_structure(
    structure_or_coords: Any,
    symbols: Sequence[str] | None = None,
    *,
    out: str | Path | None = None,
    cell: Sequence[Sequence[float]] | None = None,
    bonds: Sequence[tuple[int, int] | tuple[int, int, float]] | None = None,
    dashed_bonds: Sequence[tuple[int, int, str | None]] = (),
    polyhedra: Sequence[tuple[Sequence[int], str, float]] | Sequence[str] | str | bool | None = None,
    ring_fills: Sequence[tuple[Sequence[int], str, float]] = (),
    pore_spheres: Sequence[tuple[Sequence[float], float, str, float]] = (),
    frames: int | None = None,
    fps: int | None = None,
    elev: float = 18.0,
    start_azim: float = 28.0,
    wobble_deg: float = 0.0,
    roll: float = 0.0,
    perspective: float = 0.08,
    render_style: RenderStyle | None = None,
    radius_scale: float = 0.58,
    bond_radius: float = 0.115,
    atom_colors: dict[str, str] | None = None,
    bg_hex: str = "#FDFCF9",
    ink_hex: str = "#141619",
    dark: bool = False,
    size_px: int | tuple[int, int] | None = None,
    supersample: int | None = None,
    show_cell: bool = True,
    boundary: bool | None = None,
    supercell_reps: Sequence[int] | None = None,
    format: AnimationFormat | None = None,
    palette_mode: PaletteMode | None = None,
    dither: DitherMode | None = None,
    lossless: bool = False,
    title: str = "mintmatter 3D Turntable",
) -> AnimationResult:
    """Render a smooth, flicker-free 360° rotating turntable animation of a molecule or crystal.

    Accepts a structure file path (CIF/POSCAR/XYZ), a :class:`mintmatter.Structure`, a dict
    from :mod:`mintmatter.examples`, or raw ``(coords, symbols)``. Uses rotation-invariant
    bounding spheres (``fixed_bounds=True``) so scale, lighting, SSAO, shadows, and outlines
    never pulse or flicker across the 360° loop.
    """
    # Normalize input structure
    if symbols is None:
        if isinstance(structure_or_coords, Mapping):
            coords_arr = np.asarray(structure_or_coords["coords"], dtype=np.float64)
            syms = list(structure_or_coords["symbols"])
            if cell is None and structure_or_coords.get("cell") is not None:
                cell = structure_or_coords["cell"]
            if bonds is None and structure_or_coords.get("bonds") is not None:
                bonds = structure_or_coords["bonds"]
            if not dashed_bonds and structure_or_coords.get("dashed_bonds"):
                dashed_bonds = structure_or_coords["dashed_bonds"]
            if polyhedra is None and structure_or_coords.get("polyhedra") is not None:
                polyhedra = structure_or_coords["polyhedra"]
            if not ring_fills and structure_or_coords.get("ring_fills"):
                ring_fills = structure_or_coords["ring_fills"]
            if not pore_spheres and structure_or_coords.get("pore_spheres"):
                pore_spheres = structure_or_coords["pore_spheres"]
        else:
            expanded = _expand_structure(structure_or_coords)
            coords_arr = np.asarray(expanded["coords"], dtype=np.float64)
            syms = list(expanded["symbols"])
            if cell is None and expanded.get("cell") is not None:
                cell = expanded["cell"]
    else:
        coords_arr = np.asarray(structure_or_coords, dtype=np.float64)
        syms = list(symbols)

    style_val = render_style if render_style is not None else str(_config_matter_pref("render_style", "chimerax"))
    if style_val not in ALL_RENDER_STYLES:
        fail(f"Unknown render_style {style_val!r}.", f"Choose one of: {', '.join(ALL_RENDER_STYLES)}.")
    resolved_colors = atom_colors if atom_colors is not None else _config_matter_pref("atom_colors", None)

    cell_mat = np.asarray(cell, dtype=np.float64) if cell is not None else None
    edges = _cell_edges(cell_mat) if (cell_mat is not None and show_cell) else ()

    # Derive bonds & polyhedra automatically when omitted (matching crystal/molecule3d behavior)
    drawn_pts = coords_arr
    drawn_syms = list(syms)
    face_list: list[tuple[Sequence[int], str, float]] = []
    bond_list: list[Any] = []

    use_boundary = boundary if boundary is not None else (cell_mat is not None and bonds is None and not isinstance(polyhedra, (list, tuple)))
    if use_boundary and cell_mat is not None:
        st_work = Structure(symbols=tuple(drawn_syms), cart=drawn_pts, cell=cell_mat)
        if supercell_reps is not None:
            st_work = supercell(st_work, tuple(int(r) for r in supercell_reps))
        draw_polys = polyhedra is not False and polyhedra != []
        centres = [polyhedra] if isinstance(polyhedra, str) else (
            list(polyhedra) if isinstance(polyhedra, Sequence) and polyhedra and isinstance(polyhedra[0], str) else None
        )
        polys_c = find_polyhedra(st_work, centers=centres) if draw_polys else ()
        ds = complete_boundary(st_work, polyhedra=polys_c, bonds=guess_bonds(st_work))
        drawn_pts = np.asarray(ds.structure.cart, dtype=np.float64)
        drawn_syms = list(ds.structure.symbols)
        for p in ds.polyhedra:
            lig = list(p.ligands)
            col = _tag_colour(drawn_syms[p.center], resolved_colors, False)
            for f in _hull_faces(drawn_pts[lig]):
                face_list.append((tuple(lig[k] for k in f), col, 0.42))
        inside = {(min(p.center, j), max(p.center, j)) for p in ds.polyhedra for j in p.ligands}
        bond_list = [
            tuple(int(v) for v in b)
            for b, k in zip(ds.bonds, ds.bond_kinds)
            if (not ds.polyhedra) or ((min(b[0], b[1]), max(b[0], b[1])) not in inside and k == "covalent")
        ]
    else:
        if bonds is None:
            gb = guess_bonds(Structure(symbols=tuple(drawn_syms), cart=drawn_pts))
            bond_list = [tuple(int(v) for v in pair) for pair in gb.pairs]
        else:
            bond_list = list(bonds)
        if isinstance(polyhedra, Sequence) and not isinstance(polyhedra, str):
            face_list = [(f, c or "#1D7A8A", float(a)) for f, c, a in polyhedra]  # type: ignore[misc]

    n_frames = int(frames if frames is not None else _config_anim_pref("frames", 60))
    eff_fps = int(fps if fps is not None else _config_anim_pref("fps", 25))
    eff_size = size_px if size_px is not None else int(_config_anim_pref("size_px", 512))
    eff_ss = int(supersample if supersample is not None else _config_anim_pref("supersample", 2))

    # Precompute rotation-invariant bounding sphere radius ONCE for the entire animation!
    all_geom = [drawn_pts]
    if edges:
        all_geom.append(np.vstack([np.vstack([a, b]) for a, b in edges]))
    geom_cat = np.vstack(all_geom)
    center = 0.5 * (geom_cat.min(axis=0) + geom_cat.max(axis=0))
    radii_arr = display_radii(drawn_syms, style_val, radius_scale)  # type: ignore[arg-type]
    bound_r = max(
        float(np.max(np.linalg.norm(drawn_pts - center, axis=1) + radii_arr)),
        float(np.max(np.linalg.norm(geom_cat - center, axis=1))),
        1.0,
    )

    azims = float(start_azim) + np.linspace(0.0, 360.0, n_frames, endpoint=False)
    rendered_frames: list[np.ndarray] = []
    for k, az in enumerate(azims):
        el_k = float(elev) + float(wobble_deg) * math.sin(2.0 * math.pi * k / max(n_frames, 1))
        frame_u8, _ = render_structure_3d(
            drawn_pts,
            drawn_syms,
            bonds=bond_list,
            dashed_bonds=dashed_bonds,
            polyhedra=face_list,
            ring_fills=ring_fills,
            pore_spheres=pore_spheres,
            cell_edges=edges,
            azim=float(az),
            elev=el_k,
            roll=float(roll),
            perspective=float(perspective),
            style=style_val,  # type: ignore[arg-type]
            radius_scale=radius_scale,
            bond_radius=bond_radius,
            atom_colors=resolved_colors,
            bg_hex=bg_hex,
            ink_hex=ink_hex,
            dark=dark,
            size_px=eff_size,
            supersample=eff_ss,
            ground_shadow=(cell_mat is None),
            outward_faces=True,
            fixed_bounds=True,
            bound_radius=bound_r,
        )
        rendered_frames.append(frame_u8)

    if out is not None:
        return save_animation(
            rendered_frames,
            out,
            fps=eff_fps,
            format=format,
            palette_mode=palette_mode,
            dither=dither,
            bg_hex=bg_hex,
            lossless=lossless,
            title=title,
            render_style=style_val,
        )

    h, w = rendered_frames[0].shape[:2]
    return AnimationResult(
        path=None,
        format="frames",
        n_frames=len(rendered_frames),
        fps=eff_fps,
        size_px=(int(w), int(h)),
        render_style=style_val,
        palette_mode="truecolor",
        dither="none",
        size_bytes=sum(f.nbytes for f in rendered_frames),
        frames=tuple(rendered_frames),
    )


def _extract_gif_unique_palettes(data: bytes) -> int:
    """Count distinct Global + Local Color Tables actually stored in a GIF87a/GIF89a byte stream."""
    if len(data) < 13 or data[:3] != b"GIF":
        return 0
    palettes: set[bytes] = set()
    pos = 6
    packed = data[pos + 4]
    has_gct = bool(packed & 0x80)
    gct_size = 3 * (2 ** ((packed & 0x07) + 1)) if has_gct else 0
    pos += 7
    if has_gct:
        palettes.add(data[pos : pos + gct_size])
        pos += gct_size
    while pos < len(data):
        b = data[pos]
        if b == 0x3B:
            break
        if b == 0x21:
            pos += 2
            while pos < len(data) and data[pos] != 0:
                pos += 1 + data[pos]
            pos += 1
        elif b == 0x2C:
            if pos + 10 > len(data):
                break
            ip = data[pos + 9]
            pos += 10
            if ip & 0x80:
                lct_size = 3 * (2 ** ((ip & 0x07) + 1))
                palettes.add(data[pos : pos + lct_size])
                pos += lct_size
            pos += 1  # LZW minimum code size
            while pos < len(data) and data[pos] != 0:
                pos += 1 + data[pos]
            pos += 1
        else:
            break
    return len(palettes)


def measure_animation_flicker(
    encoded_path: str | Path,
    reference_frames: Sequence[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Measure color fidelity, background drift, and palette stability of an encoded GIF/WebP/APNG."""
    p = Path(encoded_path)
    raw_bytes = p.read_bytes()
    unique_palettes = _extract_gif_unique_palettes(raw_bytes) if raw_bytes[:3] == b"GIF" else 0
    decoded: list[np.ndarray] = []
    with Image.open(p) as im:
        n_frames = int(getattr(im, "n_frames", 1))
        for i in range(n_frames):
            im.seek(i)
            decoded.append(np.asarray(im.convert("RGB"), dtype=np.float32))

    # Background corner drift across frames
    corners = np.array([f[0, 0, :] for f in decoded], dtype=np.float32)
    bg_drift_max = float(np.max(np.abs(corners - corners[0]))) if len(corners) > 1 else 0.0

    # Mean RGB color fidelity vs original 24-bit reference frames
    color_err_mean = 0.0
    color_err_max = 0.0
    if reference_frames is not None and len(reference_frames) == len(decoded):
        diffs = [np.abs(d - np.asarray(r, dtype=np.float32)) for d, r in zip(decoded, reference_frames)]
        color_err_mean = float(np.mean([float(np.mean(df)) for df in diffs]))
        color_err_max = float(np.max([float(np.max(df)) for df in diffs]))

    # Frame-to-frame temporal brightness jump (adjacent frame mean luminance jitter)
    lums = [float(np.mean(0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2])) for f in decoded]
    lum_jitter = float(np.max(np.abs(np.diff(lums)))) if len(lums) > 1 else 0.0

    return {
        "path": str(p),
        "n_frames": len(decoded),
        "unique_palettes": unique_palettes,
        "bg_drift_max_rgb": round(bg_drift_max, 4),
        "color_error_mean_rgb": round(color_err_mean, 4),
        "color_error_max_rgb": round(color_err_max, 4),
        "max_adjacent_luma_jump": round(lum_jitter, 4),
        "size_bytes": len(raw_bytes),
    }

"""Tests for flicker-free rotating molecule/crystal animations (GIF, WebP, APNG, HTML, MP4)."""

from __future__ import annotations

import shutil
from pathlib import Path

import mintfig as mint
import numpy as np
import pytest
from PIL import Image

from mintmatter.animate import (
    AnimationResult,
    animate_structure,
    build_global_palette,
    measure_animation_flicker,
    save_animation,
)
from mintmatter.examples import build_caffeine_3d

FIX = Path(__file__).resolve().parent / "fixtures"


def test_fixed_bounds_eliminates_camera_breathing_and_depth_fog_drift() -> None:
    """Rotation-invariant fixed_bounds=True keeps molecule size and background rock-steady across 360 deg."""
    from mintmatter._render3d import render_structure_3d

    caf = build_caffeine_3d()
    # Render caffeine at face-on (0 deg) and edge-on (90 deg) with fixed_bounds=True
    im0, _ = render_structure_3d(
        caf["coords"], caf["symbols"], bonds=caf["bonds"],
        azim=0.0, elev=15.0, style="chimerax", size_px=180, supersample=1,
        bg_hex="#FDFCF9", fixed_bounds=True,
    )
    im90, _ = render_structure_3d(
        caf["coords"], caf["symbols"], bonds=caf["bonds"],
        azim=90.0, elev=15.0, style="chimerax", size_px=180, supersample=1,
        bg_hex="#FDFCF9", fixed_bounds=True,
    )
    # Corner background pixels must be 100% identical across rotation angles
    assert np.array_equal(im0[0, 0], im90[0, 0])
    assert im0.shape == im90.shape == (180, 180, 3)


def test_global_palette_gif_eliminates_palette_flicker_vs_per_frame(tmp_path: Path) -> None:
    """Locked global-palette GIF uses exactly 1 palette, 0 background drift, and faithful colors."""
    caf = build_caffeine_3d()
    base = animate_structure(
        caf,
        frames=16,
        fps=25,
        render_style="chimerax",
        size_px=200,
        supersample=1,
        bg_hex="#FDFCF9",
    )
    assert isinstance(base, AnimationResult)
    assert len(base.frames) == 16

    gif_global = tmp_path / "caffeine_global.gif"
    gif_per_frame = tmp_path / "caffeine_per_frame.gif"
    webp_out = tmp_path / "caffeine.webp"
    apng_out = tmp_path / "caffeine.apng"

    res_g = save_animation(base.frames, gif_global, fps=25, palette_mode="global", dither="bayer", bg_hex="#FDFCF9")
    res_p = save_animation(base.frames, gif_per_frame, fps=25, palette_mode="per_frame", dither="none", bg_hex="#FDFCF9")
    res_w = save_animation(base.frames, webp_out, fps=25, lossless=True)
    res_a = save_animation(base.frames, apng_out, fps=25)

    m_global = measure_animation_flicker(gif_global, base.frames)
    m_per = measure_animation_flicker(gif_per_frame, base.frames)
    m_webp = measure_animation_flicker(webp_out, base.frames)
    m_apng = measure_animation_flicker(apng_out, base.frames)

    # Global-palette GIF must have strictly ONE palette (no per-frame palette swapping!) and 0 bg drift
    assert m_global["unique_palettes"] == 1
    assert m_global["bg_drift_max_rgb"] == 0.0
    assert m_global["n_frames"] == 16
    assert res_g.palette_mode == "global"
    assert res_p.n_frames == 16
    # Per-frame quantization creates multiple distinct palettes across frames (the classic flicker cause!)
    assert m_per["unique_palettes"] > 1

    # Lossless WebP and APNG have ZERO color quantization error (exact 24-bit RGB!)
    assert m_webp["color_error_max_rgb"] == 0.0
    assert m_webp["bg_drift_max_rgb"] == 0.0
    assert m_apng["color_error_max_rgb"] == 0.0
    assert m_apng["bg_drift_max_rgb"] == 0.0
    assert res_w.format == "webp"
    assert res_a.format == "apng"


def test_animate_crystal_ink_style_and_html_turntable(tmp_path: Path) -> None:
    """Animate a periodic crystal (SrTiO3.cif) in crisp ink style to GIF, WebP, and interactive HTML."""
    gif_path = tmp_path / "srtio3_ink.gif"
    res_gif = animate_structure(
        FIX / "SrTiO3.cif",
        out=gif_path,
        frames=12,
        fps=20,
        render_style="ink",
        size_px=200,
        supersample=1,
        bg_hex="#FDFCF9",
    )
    assert res_gif.path == gif_path
    assert res_gif.render_style == "ink"
    assert res_gif.dither == "none"  # ink styles default to crisp zero-dither
    assert res_gif.size_bytes > 1000
    with Image.open(gif_path) as im:
        assert getattr(im, "n_frames", 1) == 12

    html_path = tmp_path / "srtio3_turntable.html"
    res_html = save_animation(res_gif.frames, html_path, fps=25, title="SrTiO3 Ink Turntable")
    assert res_html.format == "html"
    html_text = html_path.read_text(encoding="utf-8")
    assert "data:image/webp;base64," in html_text
    assert "SrTiO3 Ink Turntable" in html_text


def test_build_global_palette_pins_background_slot_zero() -> None:
    f0 = np.full((32, 32, 3), [253, 252, 249], dtype=np.uint8)
    f0[8:24, 8:24] = [206, 71, 61]
    pal = build_global_palette([f0], bg_rgb=(253, 252, 249))
    raw = pal.getpalette()
    assert raw is not None
    assert tuple(raw[:3]) == (253, 252, 249)


def test_mp4_without_ffmpeg_gives_actionable_explain_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    f0 = np.full((32, 32, 3), 255, dtype=np.uint8)
    with pytest.raises(mint.ExplainError, match="ffmpeg"):
        save_animation([f0, f0], tmp_path / "movie.mp4", fps=25)

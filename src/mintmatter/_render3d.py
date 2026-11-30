"""Pure-NumPy analytic Z-buffer renderer for crystal and molecule panels.

NumPy + Pillow + Matplotlib only. Spheres and cylinders are shaded per pixel
(Blinn-Phong with a hemisphere fill), with soft directional cast shadows,
screen-space ambient occlusion, depth cueing and depth-discontinuity outlines;
coordination polyhedra, ring discs and pore spheres are composited translucently.

The image is rendered at the pixel size the caller asks for (``size_px`` may be
``(width, height)``), so a panel can rasterise at its journal's combination-art dpi.
Effects that are a fixed number of pixels in the prototype (occlusion radii, blurs)
scale with the image; strokes that have a physical width (outlines, polyhedron edges,
cell edges, dashed bonds) are passed in pixels by the caller. Shadows and occlusion
are computed on a grid of at most ``LIGHTING_MAX_PX`` pixels and upsampled, which
bounds time and memory at print resolution.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from matplotlib.colors import to_rgb
from PIL import Image, ImageFilter

RenderStyle = Literal["vesta", "chimerax", "cpk"]

# Curated editorial CPK/VESTA palette (muted, publication-grade — never garish primaries)
EDITORIAL_ELEMENTS: dict[str, tuple[str, float]] = {
    # symbol: (hex_color, covalent/display radius in Å)
    "H": ("#F3F4F6", 0.34),
    "Li": ("#E8AE3B", 0.78),
    "Be": ("#6CA965", 0.56),
    "B": ("#E08A6C", 0.62),
    "C": ("#3B4252", 0.54),
    "C_top": ("#0F8B8D", 0.54),
    "N": ("#3569B0", 0.52),
    "O": ("#CE473D", 0.48),
    "F": ("#3BB273", 0.46),
    "Na": ("#9B72CF", 0.82),
    "Mg": ("#4CA66B", 0.76),
    "Al": ("#8D99AE", 0.74),
    "Si": ("#C89B54", 0.70),
    "P": ("#E07A2E", 0.64),
    "S": ("#E0B83C", 0.62),
    "Cl": ("#2FA36B", 0.58),
    "K": ("#8B62B8", 0.90),
    "Ca": ("#3D9970", 0.84),
    "Ti": ("#6C8EAD", 0.76),
    "Mn": ("#8C539E", 0.72),
    "Fe": ("#C85A32", 0.72),
    "Co": ("#1D7A8A", 0.70),
    "Ni": ("#1A936F", 0.68),
    "Cu": ("#C96D3B", 0.70),
    "Zn": ("#4B749F", 0.72),
    "Br": ("#9E3B2E", 0.64),
    "Ru": ("#0F8B8D", 0.78),
    "Pd": ("#2C6E8A", 0.74),
    "Ag": ("#A9B4C2", 0.78),
    "I": ("#7C4D9E", 0.64),
    "Cs": ("#E5A632", 1.05),
    "Pt": ("#7F8C9B", 0.76),
    "Au": ("#D9A441", 0.78),
    "Pb": ("#4A5568", 0.80),
    "Ir": ("#2D6A8E", 0.74),
    "Sr": ("#3E9A6A", 0.92),
    "Ba": ("#2F8F62", 0.96),
    "Rb": ("#7A5BA8", 0.98),
    "Sc": ("#9AA5B1", 0.76),
    "V": ("#A35D9C", 0.74),
    "Cr": ("#6B8F3A", 0.72),
    "Ga": ("#B3828A", 0.70),
    "Ge": ("#7F8F6A", 0.70),
    "As": ("#9A6FB0", 0.66),
    "Se": ("#D08A2E", 0.66),
    "Y": ("#5FA7B3", 0.86),
    "Zr": ("#6E9FB8", 0.80),
    "Nb": ("#6A9AA8", 0.78),
    "Mo": ("#4F8C8C", 0.76),
    "Rh": ("#3A7FA0", 0.74),
    "Cd": ("#C7A86A", 0.76),
    "In": ("#A77F8E", 0.76),
    "Sn": ("#7E8C99", 0.76),
    "Sb": ("#9E6BA8", 0.72),
    "Te": ("#C27A3C", 0.72),
    "La": ("#4FA0A8", 0.98),
    "Ce": ("#C9B458", 0.96),
    "Hf": ("#5D93B8", 0.80),
    "Ta": ("#5A86B0", 0.78),
    "W": ("#3F7BA8", 0.76),
    "Hg": ("#A0A8C0", 0.76),
    "Bi": ("#9B5FA0", 0.80),
}

METALLIC_ELEMENTS: frozenset[str] = frozenset({
    "Li", "Na", "K", "Mg", "Al", "Ti", "Mn", "Fe", "Co", "Ni", "Cu",
    "Zn", "Ru", "Pd", "Ag", "Cs", "Pt", "Au", "Pb", "Ir",
    "Sr", "Ba", "Rb", "Sc", "V", "Cr", "Ga", "Y", "Zr", "Nb", "Mo", "Rh", "Cd", "In", "Sn",
    "La", "Ce", "Hf", "Ta", "W", "Hg", "Bi",
})

#: Shadows and ambient occlusion are computed on at most this many pixels, then upsampled.
LIGHTING_MAX_PX = 1_500_000

#: Image size at which the prototype's fixed pixel effects were tuned (720 px x 2).
_REF_PX = 1440.0


def _element_of(symbol: str) -> str:
    """The element a tag stands for (``"C_top"`` -> ``"C"``, ``"Co3+"`` -> ``"Co"``)."""
    head = symbol.split("_", 1)[0]
    if len(head) > 1 and head[:2] in EDITORIAL_ELEMENTS:
        return head[:2]
    return head[:2] if len(head) > 1 and head[1].islower() else head[:1]


def element_color_radius(
    symbol: str,
    custom_colors: dict[str, str] | None = None,
    *,
    dark: bool = False,
) -> tuple[np.ndarray, float]:
    """Return ``(rgb_float3, radius)`` for an element symbol (or a tag such as ``C_top``)."""
    entry = EDITORIAL_ELEMENTS.get(symbol) or EDITORIAL_ELEMENTS.get(_element_of(symbol))
    base_hex, rad = entry if entry is not None else ("#5C6B73", 0.64)
    if dark and symbol == "C":
        base_hex = "#8E9AAF"
    elif dark and symbol == "Pb":
        base_hex = "#94A3B8"
    if custom_colors and symbol in custom_colors:
        base_hex = custom_colors[symbol]
    return np.asarray(to_rgb(base_hex), dtype=np.float32), float(rad)


def display_radii(symbols: Sequence[str], style: RenderStyle, radius_scale: float) -> np.ndarray:
    """Sphere radii in Å as :func:`render_structure_3d` draws them."""
    factor = {"cpk": 1.48 / 0.58, "chimerax": 0.96 / 0.58}.get(style, 1.0)
    return np.asarray([element_color_radius(s)[1] * radius_scale * factor for s in symbols])


def projected_extent(
    coords: np.ndarray,
    radii: np.ndarray,
    rot: np.ndarray,
    extra: np.ndarray | None = None,
) -> tuple[float, float]:
    """Width and height in Å of the orthographic projection (spheres and ``extra`` points)."""
    pts = np.asarray(coords, dtype=np.float64)
    geom = pts if extra is None or not len(extra) else np.vstack([pts, extra])
    center = 0.5 * (geom.min(axis=0) + geom.max(axis=0))
    rp = (pts - center) @ rot.T
    rg = (geom - center) @ rot.T
    w = max(float(np.max(rp[:, 0] + radii)), float(rg[:, 0].max())) - min(float(np.min(rp[:, 0] - radii)), float(rg[:, 0].min()))
    h = max(float(np.max(rp[:, 1] + radii)), float(rg[:, 1].max())) - min(float(np.min(rp[:, 1] - radii)), float(rg[:, 1].min()))
    return max(w, 1e-3), max(h, 1e-3)


def rotation_matrix(azim_deg: float, elev_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """Return 3×3 orthonormal camera rotation matrix (x right, y up, z toward viewer)."""
    az = np.deg2rad(azim_deg)
    el = np.deg2rad(elev_deg)
    rl = np.deg2rad(roll_deg)
    rz = np.array([[np.cos(az), -np.sin(az), 0.0], [np.sin(az), np.cos(az), 0.0], [0.0, 0.0, 1.0]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(el), -np.sin(el)], [0.0, np.sin(el), np.cos(el)]])
    ry_roll = np.array([[np.cos(rl), -np.sin(rl), 0.0], [np.sin(rl), np.cos(rl), 0.0], [0.0, 0.0, 1.0]])
    return (ry_roll @ rx @ rz).astype(np.float64)


def _shade_normals(
    nx: np.ndarray,
    ny: np.ndarray,
    nz: np.ndarray,
    base_rgb: np.ndarray,
    *,
    key_dir: np.ndarray,
    fill_dir: np.ndarray,
    spec_power: float,
    spec_strength: float,
    ambient: float,
    rim_strength: float,
    metallic: bool = False,
) -> np.ndarray:
    """Blinn-Phong + warm/cool hemisphere studio bounce + dielectric/metallic specular."""
    ndotl_key = np.clip(nx * key_dir[0] + ny * key_dir[1] + nz * key_dir[2], 0.0, 1.0)
    ndotl_fill = np.clip(nx * fill_dir[0] + ny * fill_dir[1] + nz * fill_dir[2], 0.0, 1.0)

    hx, hy, hz = key_dir[0], key_dir[1], key_dir[2] + 1.0
    hlen = np.sqrt(hx * hx + hy * hy + hz * hz)
    ndoth = np.clip((nx * hx + ny * hy + nz * hz) / hlen, 0.0, 1.0)
    spec = (ndoth ** (spec_power * (0.72 if metallic else 1.0))) * (spec_strength * (1.28 if metallic else 1.0))

    # Subtle sky-to-ground hemisphere tint (screen -y is UP -> cool sky; +y is DOWN -> warm studio bounce)
    up_t = np.clip(0.5 - 0.5 * ny, 0.0, 1.0)[:, None]
    hemi = np.array([0.96, 0.99, 1.04], dtype=np.float32) * up_t + np.array([1.03, 1.00, 0.96], dtype=np.float32) * (1.0 - up_t)

    # Studio Fresnel rim reflection
    rim = ((1.0 - np.clip(nz, 0.0, 1.0)) ** 2.3) * (rim_strength * (1.25 if metallic else 1.0))

    diffuse = ambient + 0.68 * ndotl_key + 0.18 * ndotl_fill
    lit = base_rgb[None, :] * diffuse[:, None] * hemi
    # Metals tint their specular highlight toward base metal hue; dielectrics reflect neutral studio white
    spec_col = (0.45 * base_rgb + 0.55) if metallic else np.array([1.0, 0.99, 0.97], dtype=np.float32)
    lit += spec_col[None, :] * spec[:, None]
    lit += (0.55 * base_rgb + 0.45)[None, :] * rim[:, None]
    return np.clip(lit, 0.0, 1.0)


def _draw_segment_aa(
    img: np.ndarray,
    zbuf: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    color_rgb: np.ndarray,
    alpha: float,
    width_px: float,
    *,
    z_bias: float = 0.0,
    dashed: bool = False,
    dash_px: float = 9.0,
    gap_px: float = 6.0,
) -> None:
    """Rasterize a crisp anti-aliased 3D line segment depth-tested against ``zbuf``."""
    h, w = zbuf.shape
    dx = float(p1[0] - p0[0])
    dy = float(p1[1] - p0[1])
    length = float(np.hypot(dx, dy))
    if length < 1e-4:
        return
    pad = width_px + 2.0
    x0 = max(0, int(np.floor(min(p0[0], p1[0]) - pad)))
    x1 = min(w - 1, int(np.ceil(max(p0[0], p1[0]) + pad)))
    y0 = max(0, int(np.floor(min(p0[1], p1[1]) - pad)))
    y1 = min(h - 1, int(np.ceil(max(p0[1], p1[1]) + pad)))
    if x1 < x0 or y1 < y0:
        return

    yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
    ux, uy = dx / length, dy / length
    rx = xx - p0[0]
    ry = yy - p0[1]
    proj = rx * ux + ry * uy
    t = np.clip(proj / length, 0.0, 1.0)
    cx = p0[0] + t * dx
    cy = p0[1] + t * dy
    dist = np.hypot(xx - cx, yy - cy)

    cov = np.clip(0.5 * width_px + 0.7 - dist, 0.0, 1.0)
    if dashed:
        period = dash_px + gap_px
        phase = (t * length) % period
        cov = np.where(phase <= dash_px, cov, 0.0)
    z_line = p0[2] + t * (p1[2] - p0[2]) + z_bias
    vis = (cov > 0.01) & (z_line >= zbuf[y0 : y1 + 1, x0 : x1 + 1])
    if not np.any(vis):
        return
    a = (cov[vis] * alpha)[:, None]
    patch = img[y0 : y1 + 1, x0 : x1 + 1]
    patch[vis, :3] = patch[vis, :3] * (1.0 - a) + color_rgb[None, :] * a
    patch[vis, 3] = np.clip(patch[vis, 3] + a[:, 0] * (1.0 - patch[vis, 3]), 0.0, 1.0)


def _rasterize_triangle_translucent(
    img: np.ndarray,
    zbuf: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    face_rgb: np.ndarray,
    alpha: float,
    *,
    fresnel_glass: bool = True,
) -> None:
    """Alpha-blend a directional-lit cut-glass translucent 3D triangle against opaque ``zbuf``."""
    h, w = zbuf.shape
    x0 = max(0, int(np.floor(min(v0[0], v1[0], v2[0]))))
    x1 = min(w - 1, int(np.ceil(max(v0[0], v1[0], v2[0]))))
    y0 = max(0, int(np.floor(min(v0[1], v1[1], v2[1]))))
    y1 = min(h - 1, int(np.ceil(max(v0[1], v1[1], v2[1]))))
    if x1 < x0 or y1 < y0:
        return

    denom = (v1[1] - v2[1]) * (v0[0] - v2[0]) + (v2[0] - v1[0]) * (v0[1] - v2[1])
    if abs(denom) < 1e-6:
        return

    yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
    w0 = ((v1[1] - v2[1]) * (xx - v2[0]) + (v2[0] - v1[0]) * (yy - v2[1])) / denom
    w1 = ((v2[1] - v0[1]) * (xx - v2[0]) + (v0[0] - v2[0]) * (yy - v2[1])) / denom
    w2 = 1.0 - w0 - w1
    inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
    if not np.any(inside):
        return

    z_tri = w0 * v0[2] + w1 * v1[2] + w2 * v2[2]
    vis = inside & (z_tri >= zbuf[y0 : y1 + 1, x0 : x1 + 1])
    if not np.any(vis):
        return

    patch = img[y0 : y1 + 1, x0 : x1 + 1]
    if fresnel_glass:
        # Subtle cut-glass facet sheen: slightly clearer center, crisper tinted edge near triangle rims
        edge_prox = 1.0 - np.clip(3.0 * np.minimum(np.minimum(w0[vis], w1[vis]), w2[vis]), 0.0, 1.0)
        a_pix = np.clip(alpha * (0.86 + 0.34 * (edge_prox ** 1.6)), 0.0, 0.92).astype(np.float32)[:, None]
        rgb_pix = np.clip(face_rgb[None, :] + 0.08 * (edge_prox ** 2.0)[:, None], 0.0, 1.0)
        patch[vis, :3] = patch[vis, :3] * (1.0 - a_pix) + rgb_pix * a_pix
        patch[vis, 3] = np.clip(patch[vis, 3] + a_pix[:, 0] * (1.0 - patch[vis, 3]), 0.0, 1.0)
    else:
        patch[vis, :3] = patch[vis, :3] * (1.0 - alpha) + face_rgb[None, :] * alpha
        patch[vis, 3] = np.clip(patch[vis, 3] + alpha * (1.0 - patch[vis, 3]), 0.0, 1.0)


def _rasterize_translucent_sphere(
    img: np.ndarray,
    zbuf: np.ndarray,
    center_s: np.ndarray,
    rad_px: float,
    base_rgb: np.ndarray,
    alpha: float,
    *,
    key_dir: np.ndarray,
    dark: bool = False,
) -> None:
    """Composite a luminous Fresnel glass pore sphere (iconic MOF/zeolite nanopore marker)."""
    H, W = zbuf.shape
    sx, sy, sz = float(center_s[0]), float(center_s[1]), float(center_s[2])
    if rad_px < 2.0:
        return
    x0 = max(0, int(np.floor(sx - rad_px - 1)))
    x1 = min(W - 1, int(np.ceil(sx + rad_px + 1)))
    y0 = max(0, int(np.floor(sy - rad_px - 1)))
    y1 = min(H - 1, int(np.ceil(sy + rad_px + 1)))
    if x1 < x0 or y1 < y0:
        return

    yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
    dx = (xx - sx) / rad_px
    dy = (yy - sy) / rad_px
    r2 = dx * dx + dy * dy
    inside = r2 <= 1.0
    if not np.any(inside):
        return

    nz = np.sqrt(np.maximum(0.0, 1.0 - r2))
    z_front = (sz + rad_px * nz).astype(np.float32)
    zb_slice = zbuf[y0 : y1 + 1, x0 : x1 + 1]
    vis = inside & (z_front >= zb_slice)
    if not np.any(vis):
        return

    nx_v = dx[vis].astype(np.float32)
    ny_v = dy[vis].astype(np.float32)
    nz_v = nz[vis].astype(np.float32)

    ndotl = np.clip(nx_v * key_dir[0] + ny_v * key_dir[1] + nz_v * key_dir[2], 0.0, 1.0)
    hx, hy, hz = key_dir[0], key_dir[1], key_dir[2] + 1.0
    hlen = np.sqrt(hx * hx + hy * hy + hz * hz)
    ndoth = np.clip((nx_v * hx + ny_v * hy + nz_v * hz) / hlen, 0.0, 1.0)
    spec = (ndoth ** 42.0) * 0.65
    fresnel = (1.0 - nz_v) ** 1.8

    # Soft translucent center glowing smoothly brighter/richer at the spherical limb
    a_pix = np.clip(alpha * (0.62 + 0.72 * fresnel) + 0.35 * spec, 0.0, 0.92)[:, None]
    tint = base_rgb * (0.58 + 0.52 * ndotl[:, None]) + np.array([1.0, 0.98, 0.92], dtype=np.float32)[None, :] * spec[:, None]
    if dark:
        tint = tint + base_rgb[None, :] * (0.28 * fresnel[:, None])
    tint = np.clip(tint, 0.0, 1.0)

    patch = img[y0 : y1 + 1, x0 : x1 + 1]
    patch[vis, :3] = patch[vis, :3] * (1.0 - a_pix) + tint * a_pix
    patch[vis, 3] = np.clip(patch[vis, 3] + a_pix[:, 0] * (1.0 - patch[vis, 3]), 0.0, 1.0)


def _rasterize_cylinder(
    img: np.ndarray,
    zbuf: np.ndarray,
    obj_mask: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    b_rad_px: float,
    rgb_a: np.ndarray,
    rgb_b: np.ndarray,
    *,
    dual_color: bool,
    fixed_rgb: np.ndarray | None,
    key_dir: np.ndarray,
    fill_dir: np.ndarray,
    spec_pow: float,
    spec_str: float,
    amb: float,
) -> None:
    """Rasterize one exact 3D shaded cylinder into ``(img, zbuf, obj_mask)``."""
    H, W = zbuf.shape
    v = p2 - p1
    len3 = float(np.linalg.norm(v))
    len2 = float(np.hypot(v[0], v[1]))
    if len3 < 1e-4 or len2 < 1e-3:
        return
    ux, uy = v[0] / len2, v[1] / len2
    px_n, py_n = -uy, ux
    vz_over_l3 = float(v[2] / len3)
    v2_over_l3 = float(len2 / len3)

    pad = b_rad_px + 2.0
    x0 = max(0, int(np.floor(min(p1[0], p2[0]) - pad)))
    x1 = min(W - 1, int(np.ceil(max(p1[0], p2[0]) + pad)))
    y0 = max(0, int(np.floor(min(p1[1], p2[1]) - pad)))
    y1 = min(H - 1, int(np.ceil(max(p1[1], p2[1]) + pad)))
    if x1 < x0 or y1 < y0:
        return

    yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
    rx = xx - p1[0]
    ry = yy - p1[1]
    t = (rx * ux + ry * uy) / len2
    d = (rx * px_n + ry * py_n) / b_rad_px
    inside = (t >= 0.0) & (t <= 1.0) & (d * d <= 1.0)
    if not np.any(inside):
        return

    h_cyl = np.sqrt(np.maximum(0.0, 1.0 - d * d))
    z_axis = p1[2] + t * v[2]
    z_pix = (z_axis + b_rad_px * h_cyl / max(v2_over_l3, 0.35)).astype(np.float32)
    zb_slice = zbuf[y0 : y1 + 1, x0 : x1 + 1]
    vis = inside & (z_pix > zb_slice)
    if not np.any(vis):
        return

    dd = d[vis].astype(np.float32)
    hh = h_cyl[vis].astype(np.float32)
    nx = dd * px_n - hh * vz_over_l3 * ux
    ny = dd * py_n - hh * vz_over_l3 * uy
    nz = hh * v2_over_l3
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nx, ny, nz = nx / nlen, ny / nlen, nz / nlen

    if fixed_rgb is not None:
        c_vis = np.broadcast_to(fixed_rgb, (nx.size, 3))
    elif dual_color:
        tt = t[vis]
        w_b = np.clip((tt - 0.48) / 0.04, 0.0, 1.0).astype(np.float32)[:, None]
        c_vis = rgb_a[None, :] * (1.0 - w_b) + rgb_b[None, :] * w_b
    else:
        c_vis = np.broadcast_to(np.array([0.62, 0.66, 0.71], dtype=np.float32), (nx.size, 3))

    ndotl_k = np.clip(nx * key_dir[0] + ny * key_dir[1] + nz * key_dir[2], 0.0, 1.0)
    ndotl_f = np.clip(nx * fill_dir[0] + ny * fill_dir[1] + nz * fill_dir[2], 0.0, 1.0)
    hx, hy, hz = key_dir[0], key_dir[1], key_dir[2] + 1.0
    hlen = np.sqrt(hx * hx + hy * hy + hz * hz)
    ndoth = np.clip((nx * hx + ny * hy + nz * hz) / hlen, 0.0, 1.0)
    spec = (ndoth ** (spec_pow * 0.75)) * (spec_str * 0.85)
    diff = amb + 0.66 * ndotl_k + 0.18 * ndotl_f
    shaded = np.clip(c_vis * diff[:, None] + spec[:, None], 0.0, 1.0)

    zb_slice[vis] = z_pix[vis]
    obj_mask[y0 : y1 + 1, x0 : x1 + 1][vis] = True
    patch = img[y0 : y1 + 1, x0 : x1 + 1]
    patch[vis, :3] = shaded
    patch[vis, 3] = 1.0


def _compute_directional_shadow(
    scr_pts: np.ndarray,
    scr_radii: np.ndarray,
    zbuf: np.ndarray,
    obj_mask: np.ndarray,
    key_dir: np.ndarray,
    strength: float,
    res: float = 1.0,
) -> np.ndarray:
    """Fast directional shadow map in screen-key space for soft inter-atom/inter-layer cast shadows.

    ``res`` is the image size relative to the 1440 px the constants were tuned at.
    """
    if strength <= 0.0 or not np.any(obj_mask):
        return np.ones_like(zbuf, dtype=np.float32)

    H, W = zbuf.shape
    # Build orthonormal basis for directional key light (z_L = along key_dir toward light)
    lz = key_dir.astype(np.float64)
    lz /= np.linalg.norm(lz)
    ref = np.array([0.0, 1.0, 0.0]) if abs(lz[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    lx = np.cross(ref, lz)
    lx /= np.linalg.norm(lx)
    ly = np.cross(lz, lx)

    # Project all atom centers into light space
    cx0, cy0, cz0 = 0.5 * W, 0.5 * H, float(np.mean(scr_pts[:, 2]))
    rel_atoms = scr_pts - np.array([cx0, cy0, cz0])
    ax_l = rel_atoms @ lx
    ay_l = rel_atoms @ ly
    az_l = rel_atoms @ lz

    S = 220
    lmin_x = float(np.min(ax_l - scr_radii)) - 12.0
    lmax_x = float(np.max(ax_l + scr_radii)) + 12.0
    lmin_y = float(np.min(ay_l - scr_radii)) - 12.0
    lmax_y = float(np.max(ay_l + scr_radii)) + 12.0
    lspan = max(lmax_x - lmin_x, lmax_y - lmin_y, 1.0)
    lscale = (S - 12) / lspan

    smap = np.full((S, S), -1e12, dtype=np.float32)
    for idx in range(len(scr_pts)):
        sr_l = float(scr_radii[idx]) * lscale * 0.92
        if sr_l < 0.6:
            continue
        sx_l = (ax_l[idx] - lmin_x) * lscale + 6.0
        sy_l = (ay_l[idx] - lmin_y) * lscale + 6.0
        x0 = max(0, int(np.floor(sx_l - sr_l)))
        x1 = min(S - 1, int(np.ceil(sx_l + sr_l)))
        y0 = max(0, int(np.floor(sy_l - sr_l)))
        y1 = min(S - 1, int(np.ceil(sy_l + sr_l)))
        if x1 < x0 or y1 < y0:
            continue
        yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
        r2 = ((xx - sx_l) / sr_l) ** 2 + ((yy - sy_l) / sr_l) ** 2
        ins = r2 <= 1.0
        if not np.any(ins):
            continue
        z_surf = (az_l[idx] + float(scr_radii[idx]) * np.sqrt(np.maximum(0.0, 1.0 - r2))).astype(np.float32)
        sl = smap[y0 : y1 + 1, x0 : x1 + 1]
        sl[ins] = np.maximum(sl[ins], z_surf[ins])

    # Evaluate shadow test only on visible foreground pixels (vectorized!)
    py, px = np.nonzero(obj_mask)
    rx = px.astype(np.float64) - cx0
    ry = py.astype(np.float64) - cy0
    rz = zbuf[py, px].astype(np.float64) - cz0

    u_l = ((rx * lx[0] + ry * lx[1] + rz * lx[2]) - lmin_x) * lscale + 6.0
    v_l = ((rx * ly[0] + ry * ly[1] + rz * ly[2]) - lmin_y) * lscale + 6.0
    z_l = (rx * lz[0] + ry * lz[1] + rz * lz[2]).astype(np.float32)

    bias = max(float(np.mean(scr_radii)) * 0.42, 4.0 * res)
    # 5-tap PCF soft shadow kernel
    occ_hits = np.zeros(py.size, dtype=np.float32)
    for du, dv in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
        ui = np.clip(np.rint(u_l + du).astype(np.int32), 0, S - 1)
        vi = np.clip(np.rint(v_l + dv).astype(np.int32), 0, S - 1)
        occ_hits += (smap[vi, ui] > (z_l + bias)).astype(np.float32)
    sh_val = (occ_hits / 5.0) * strength

    sh_map = np.zeros((H, W), dtype=np.float32)
    sh_map[py, px] = sh_val
    sh_u8 = (np.clip(sh_map, 0.0, 1.0) * 255.0).astype(np.uint8)
    sh_soft = np.asarray(Image.fromarray(sh_u8, mode="L").filter(ImageFilter.GaussianBlur(radius=1.8 * res)), dtype=np.float32) / 255.0
    return 1.0 - sh_soft


def _compute_ssao(zbuf: np.ndarray, mask: np.ndarray, span_z: float, strength: float, px: float = 1.0) -> np.ndarray:
    """12-direction, three-radius screen-space ambient occlusion; ``px`` scales the radii."""
    if strength <= 0.0 or not np.any(mask):
        return np.ones_like(zbuf, dtype=np.float32)

    h, w = zbuf.shape
    occ = np.zeros((h, w), dtype=np.float32)
    z_clean = np.where(mask, zbuf, -1e9)

    angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    radii = tuple(max(1.0, r * px) for r in (5, 11, 20))
    weights = (1.0, 0.85, 0.55)
    z_scale = max(span_z, 1.0) * 0.155
    total_w = 0.0
    for rad, wt in zip(radii, weights):
        for ang in angles:
            sx = round(float(np.cos(ang)) * rad)
            sy = round(float(np.sin(ang)) * rad)
            if sx == 0 and sy == 0:
                continue
            shifted = np.full_like(z_clean, -1e9)
            src_y0 = max(0, -sy)
            src_y1 = min(h, h - sy)
            src_x0 = max(0, -sx)
            src_x1 = min(w, w - sx)
            dst_y0 = max(0, sy)
            dst_y1 = min(h, h + sy)
            dst_x0 = max(0, sx)
            dst_x1 = min(w, w + sx)
            shifted[dst_y0:dst_y1, dst_x0:dst_x1] = z_clean[src_y0:src_y1, src_x0:src_x1]

            dz = shifted - z_clean
            hit = np.clip((dz - z_scale * 0.04) / z_scale, 0.0, 1.0) * np.exp(-np.maximum(dz, 0.0) / (z_scale * 2.5))
            occ += np.where(mask & (shifted > -1e8), hit * wt, 0.0)
            total_w += wt

    occ_norm = np.clip(occ / max(total_w * 0.40, 1e-6), 0.0, 1.0)
    occ_u8 = (occ_norm * 255.0).astype(np.uint8)
    occ_smooth = np.asarray(Image.fromarray(occ_u8, mode="L").filter(ImageFilter.GaussianBlur(radius=1.2 * px)), dtype=np.float32) / 255.0
    return 1.0 - strength * occ_smooth


def render_structure_3d(
    coords: np.ndarray,
    symbols: Sequence[str],
    *,
    bonds: Sequence[tuple[int, int] | tuple[int, int, float]] = (),
    dashed_bonds: Sequence[tuple[int, int, str | None]] = (),
    polyhedra: Sequence[tuple[Sequence[int], str, float]] = (),
    ring_fills: Sequence[tuple[Sequence[int], str, float]] = (),
    pore_spheres: Sequence[tuple[Sequence[float], float, str, float]] = (),
    cell_edges: Sequence[tuple[np.ndarray, np.ndarray]] = (),
    azim: float = 28.0,
    elev: float = 18.0,
    roll: float = 0.0,
    perspective: float = 0.0,
    style: RenderStyle = "vesta",
    radius_scale: float = 0.58,
    bond_radius: float = 0.115,
    dual_color_bonds: bool = True,
    bond_color: str | None = None,
    atom_colors: dict[str, str] | None = None,
    bg_hex: str = "#FFFFFF",
    ink_hex: str = "#1B2228",
    dark: bool = False,
    ao_strength: float = 0.42,
    shadow_strength: float = 0.24,
    silhouette_strength: float = 0.88,
    silhouette_px: float = 1.9,
    ground_shadow: bool = True,
    size_px: int | tuple[int, int] = 760,
    supersample: int = 2,
    margin: float = 0.105,
    edge_px: float | None = None,
    cell_px: float | None = None,
    dash_px: tuple[float, float, float] | None = None,
    min_bond_px: float = 1.6,
    outward_faces: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a structure into an RGB uint8 image of ``size_px`` (``n`` or ``(width, height)``).

    Stroke widths are in output pixels: ``silhouette_px`` (outline), ``edge_px``
    (polyhedron edges), ``cell_px`` (cell outline), ``dash_px`` (width, dash, gap of
    dashed bonds and cell edges) and ``min_bond_px`` (smallest bond radius). Unset ones
    keep the prototype's values. ``margin`` is the empty border, as a fraction of the
    shorter side. With ``outward_faces`` the polyhedron faces are ordered anticlockwise
    seen from outside, and edges on the far side of a polyhedron are drawn faint.
    """
    pts = np.asarray(coords, dtype=np.float64)
    if len(pts) == 0:
        raise ValueError("render_structure_3d needs at least one atom")
    out_w, out_h = (int(size_px), int(size_px)) if np.isscalar(size_px) else (int(size_px[0]), int(size_px[1]))
    ss = max(1, int(supersample))
    px = min(out_w, out_h) * ss / _REF_PX  # effect scale relative to the tuned size
    edge_w = (edge_px if edge_px is not None else 1.20) * ss
    cell_w = (cell_px if cell_px is not None else 1.15) * ss
    d_w, d_on, d_off = (dash_px if dash_px is not None else (3.0, 7.0, 5.0))
    d_w, d_on, d_off = d_w * ss, d_on * ss, d_off * ss
    rot = rotation_matrix(azim, elev, roll)

    all_geom = [pts]
    if cell_edges:
        all_geom.append(np.vstack([np.vstack([a, b]) for a, b in cell_edges]))
    geom_cat = np.vstack(all_geom)
    center = 0.5 * (geom_cat.min(axis=0) + geom_cat.max(axis=0))

    rot_pts = (pts - center) @ rot.T
    rot_geom = (geom_cat - center) @ rot.T

    # Subtle perspective foreshortening if requested (cinematic ChimeraX feel)
    max_extent = max(float(np.max(np.abs(rot_geom))), 1.0)
    cam_dist = max_extent / max(perspective, 1e-4) if perspective > 1e-4 else 0.0

    def _persp_factor(z_val: np.ndarray | float) -> np.ndarray | float:
        if cam_dist <= 0.0:
            return 1.0
        return cam_dist / np.maximum(cam_dist - z_val, 0.35 * cam_dist)

    rgbs: list[np.ndarray] = []
    radii: list[float] = []
    is_metal: list[bool] = []
    for sym in symbols:
        c, r = element_color_radius(sym, atom_colors, dark=dark)
        rgbs.append(c)
        is_metal.append(sym in METALLIC_ELEMENTS)
        if style == "cpk":
            radii.append(r * 1.48 * radius_scale / 0.58)
        elif style == "chimerax":
            radii.append(r * 0.96 * radius_scale / 0.58)
        else:
            radii.append(r * radius_scale)
    radii_arr = np.asarray(radii, dtype=np.float64)

    pf_pts = _persp_factor(rot_pts[:, 2])
    pf_geom = _persp_factor(rot_geom[:, 2])
    proj_pts_x = rot_pts[:, 0] * pf_pts
    proj_pts_y = rot_pts[:, 1] * pf_pts
    proj_rad = radii_arr * pf_pts

    xmin = min(float(np.min(proj_pts_x - proj_rad)), float(np.min(rot_geom[:, 0] * pf_geom)))
    xmax = max(float(np.max(proj_pts_x + proj_rad)), float(np.max(rot_geom[:, 0] * pf_geom)))
    ymin = min(float(np.min(proj_pts_y - proj_rad)), float(np.min(rot_geom[:, 1] * pf_geom)))
    ymax = max(float(np.max(proj_pts_y + proj_rad)), float(np.max(rot_geom[:, 1] * pf_geom)))
    zmin = float(np.min(rot_pts[:, 2] - radii_arr))
    zmax = float(np.max(rot_pts[:, 2] + radii_arr))

    W = out_w * ss
    H = out_h * ss
    pad = margin * min(W, H)
    scale = min((W - 2.0 * pad) / max(xmax - xmin, 1.0), (H - 2.0 * pad) / max(ymax - ymin, 1.0))
    cx_w = 0.5 * (xmin + xmax)
    cy_w = 0.5 * (ymin + ymax)

    def to_screen(p3: np.ndarray) -> np.ndarray:
        pf = _persp_factor(p3[..., 2])
        sx = (p3[..., 0] * pf - cx_w) * scale + 0.5 * W
        sy = 0.5 * H - (p3[..., 1] * pf - cy_w) * scale
        sz = p3[..., 2] * scale
        return np.stack([sx, sy, sz], axis=-1)

    scr_pts = to_screen(rot_pts)
    scr_radii = proj_rad * scale
    scr_zmin = zmin * scale
    scr_zmax = zmax * scale
    scr_span_z = max(scr_zmax - scr_zmin, 1.0)

    bg_rgb = np.asarray(to_rgb(bg_hex), dtype=np.float32)
    ink_rgb = np.asarray(to_rgb(ink_hex), dtype=np.float32)
    img = np.zeros((H, W, 4), dtype=np.float32)
    img[..., :3] = bg_rgb[None, None, :]
    img[..., 3] = 0.0
    zbuf = np.full((H, W), -1e12, dtype=np.float32)
    obj_mask = np.zeros((H, W), dtype=bool)

    key_dir = np.array([-0.42, -0.52, 0.74], dtype=np.float32)
    key_dir /= np.linalg.norm(key_dir)
    fill_dir = np.array([0.65, 0.35, 0.67], dtype=np.float32)
    fill_dir /= np.linalg.norm(fill_dir)

    if style == "chimerax":
        spec_pow, spec_str, amb, rim = 28.0, 0.28, 0.30, 0.16
    elif style == "cpk":
        spec_pow, spec_str, amb, rim = 22.0, 0.24, 0.28, 0.14
    else:  # vesta glossy
        spec_pow, spec_str, amb, rim = 52.0, 0.48, 0.26, 0.19

    if ground_shadow and not dark:
        # A soft contact shadow under the structure; only the rows it reaches are touched.
        short = float(min(W, H))
        sh_cx = 0.5 * W
        sh_cy = min(H - 0.055 * short, float(np.max(scr_pts[:, 1] + scr_radii)) + 0.042 * short)
        sh_rx = max(0.24 * min(W, 1.6 * H), 0.46 * (float(np.max(scr_pts[:, 0] + scr_radii)) - float(np.min(scr_pts[:, 0] - scr_radii))))
        sh_ry = 0.046 * short
        reach = sh_ry * 1.6  # exp(-2.4 d^2) * 0.095 < 0.2/255 beyond this
        r0, r1 = max(0, int(sh_cy - reach)), min(H, int(sh_cy + reach) + 1)
        if r1 > r0:
            yy, xx = np.ogrid[r0:r1, 0:W]
            d2 = ((xx - sh_cx) / sh_rx) ** 2 + ((yy - sh_cy) / sh_ry) ** 2
            sh_a = (np.exp(-2.4 * d2) * 0.095).astype(np.float32)
            band = img[r0:r1]
            band[..., :3] = band[..., :3] * (1.0 - sh_a[..., None]) + ink_rgb[None, None, :] * sh_a[..., None]
            band[..., 3] = np.clip(band[..., 3] + sh_a, 0.0, 1.0)

    # 1. Rasterize opaque 3D spheres
    for idx in range(len(rot_pts)):
        sx, sy, sz = float(scr_pts[idx, 0]), float(scr_pts[idx, 1]), float(scr_pts[idx, 2])
        sr = float(scr_radii[idx])
        if sr < 0.8:
            continue
        x0 = max(0, int(np.floor(sx - sr - 1)))
        x1 = min(W - 1, int(np.ceil(sx + sr + 1)))
        y0 = max(0, int(np.floor(sy - sr - 1)))
        y1 = min(H - 1, int(np.ceil(sy + sr + 1)))
        if x1 < x0 or y1 < y0:
            continue

        yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
        dx = (xx - sx) / sr
        dy = (yy - sy) / sr
        r2 = dx * dx + dy * dy
        inside = r2 <= 1.0
        if not np.any(inside):
            continue

        nz = np.sqrt(np.maximum(0.0, 1.0 - r2))
        z_pix = (sz + sr * nz).astype(np.float32)
        zb_slice = zbuf[y0 : y1 + 1, x0 : x1 + 1]
        vis = inside & (z_pix > zb_slice)
        if not np.any(vis):
            continue

        shaded = _shade_normals(
            dx[vis].astype(np.float32),
            dy[vis].astype(np.float32),
            nz[vis].astype(np.float32),
            rgbs[idx],
            key_dir=key_dir,
            fill_dir=fill_dir,
            spec_power=spec_pow,
            spec_strength=spec_str,
            ambient=amb,
            rim_strength=rim,
            metallic=is_metal[idx],
        )
        zb_slice[vis] = z_pix[vis]
        obj_mask[y0 : y1 + 1, x0 : x1 + 1][vis] = True
        patch = img[y0 : y1 + 1, x0 : x1 + 1]
        patch[vis, :3] = shaded
        patch[vis, 3] = 1.0

    # 2. Rasterize 3D shaded bond cylinders (single or parallel twin double bonds)
    b_rad_px = max(min_bond_px * ss, bond_radius * scale)
    fixed_bond_rgb = np.asarray(to_rgb(bond_color), dtype=np.float32) if bond_color else None
    if style != "cpk":
        for bond_item in bonds:
            if len(bond_item) == 3:
                i, j, b_ord = int(bond_item[0]), int(bond_item[1]), float(bond_item[2])
            else:
                i, j, b_ord = int(bond_item[0]), int(bond_item[1]), 1.0
            p1, p2 = scr_pts[i], scr_pts[j]
            pf_mid = float(_persp_factor(0.5 * (rot_pts[i, 2] + rot_pts[j, 2])))
            rad_here = b_rad_px * pf_mid
            if b_ord >= 1.8:
                v2 = p2[:2] - p1[:2]
                l2 = max(float(np.hypot(v2[0], v2[1])), 1e-4)
                n_off = np.array([-v2[1] / l2, v2[0] / l2, 0.0], dtype=np.float64) * (rad_here * 0.92)
                sub_r = rad_here * 0.64
                for sign in (-1.0, 1.0):
                    _rasterize_cylinder(
                        img, zbuf, obj_mask, p1 + sign * n_off, p2 + sign * n_off, sub_r,
                        rgbs[i], rgbs[j],
                        dual_color=dual_color_bonds, fixed_rgb=fixed_bond_rgb,
                        key_dir=key_dir, fill_dir=fill_dir, spec_pow=spec_pow, spec_str=spec_str, amb=amb,
                    )
            else:
                _rasterize_cylinder(
                    img, zbuf, obj_mask, p1, p2, rad_here,
                    rgbs[i], rgbs[j],
                    dual_color=dual_color_bonds, fixed_rgb=fixed_bond_rgb,
                    key_dir=key_dir, fill_dir=fill_dir, spec_pow=spec_pow, spec_str=spec_str, amb=amb,
                )

    # 3. Directional soft cast shadows + SSAO crevices, on a lighting grid of at most
    #    LIGHTING_MAX_PX pixels (both are smooth, so upsampling loses nothing visible).
    if (shadow_strength > 0.0 or ao_strength > 0.0) and np.any(obj_mask):
        f = max(1, math.ceil(math.sqrt(W * H / LIGHTING_MAX_PX)))
        z_l = zbuf[::f, ::f]
        m_l = obj_mask[::f, ::f]
        light = np.ones(z_l.shape, dtype=np.float32)
        if shadow_strength > 0.0:
            pts_l = scr_pts / np.array([f, f, f], dtype=np.float64)
            light *= _compute_directional_shadow(pts_l, scr_radii / f, z_l / f, m_l, key_dir, shadow_strength, res=px / f)
        if ao_strength > 0.0:
            light *= _compute_ssao(z_l, m_l, scr_span_z, ao_strength, px=px / f)
        if f > 1:
            light = np.asarray(Image.fromarray(light, mode="F").resize((W, H), Image.Resampling.BILINEAR), dtype=np.float32)
        img[obj_mask, :3] *= light[obj_mask, None]
        del light

    # 4. Subtle atmospheric depth cueing
    if np.any(obj_mask) and scr_span_z > 1.0:
        depth_t = np.clip((scr_zmax - zbuf) / scr_span_z, 0.0, 1.0)
        fog = (depth_t ** 1.4) * (0.10 if not dark else 0.14)
        img[obj_mask, :3] = img[obj_mask, :3] * (1.0 - fog[obj_mask, None]) + bg_rgb[None, :] * fog[obj_mask, None]

    # 5. Smooth anti-aliased ChimeraX depth-discontinuity ink silhouettes
    if silhouette_strength > 0.0 and np.any(obj_mask):
        r_sil = max(1, round(silhouette_px * ss * 0.70))
        z_pad = np.pad(zbuf, r_sil, mode="constant", constant_values=-1e12)
        m_pad = np.pad(obj_mask, r_sil, mode="constant", constant_values=False)
        # Outline strength as uint8: 239 outside the object, 158 at interior depth jumps.
        edge_u8 = np.zeros((H, W), dtype=np.uint8)
        z_thresh = max(scr_span_z * 0.085, float(np.mean(scr_radii)) * 0.55)
        outside = ~obj_mask
        for dy in (-r_sil, 0, r_sil):
            for dx in (-r_sil, 0, r_sil):
                if dx == 0 and dy == 0:
                    continue
                nb_m = m_pad[r_sil + dy : r_sil + dy + H, r_sil + dx : r_sil + dx + W]
                nb_z = z_pad[r_sil + dy : r_sil + dy + H, r_sil + dx : r_sil + dx + W]
                int_hit = obj_mask & nb_m
                int_hit &= (nb_z - zbuf) > z_thresh
                edge_u8[int_hit & (edge_u8 < 158)] = 158
                edge_u8[outside & nb_m] = 239
        del z_pad, m_pad, outside
        edge_aa = np.asarray(Image.fromarray(edge_u8, mode="L").filter(ImageFilter.GaussianBlur(radius=0.8 * max(1.0, r_sil / 2.6))), dtype=np.float32) / 255.0
        sil_col = ink_rgb if not dark else np.array([0.04, 0.07, 0.07], dtype=np.float32)
        sil_a = np.clip(edge_aa * silhouette_strength * 1.12, 0.0, 0.95)
        has_sil = sil_a > 0.02
        img[has_sil, :3] = img[has_sil, :3] * (1.0 - sil_a[has_sil, None]) + sil_col[None, :] * sil_a[has_sil, None]
        img[has_sil, 3] = np.clip(img[has_sil, 3] + sil_a[has_sil] * (1.0 - img[has_sil, 3]), 0.0, 1.0)

    # 6. 3D Translucent Aromatic Ring Discs (soft shaded polygons inside aromatic rings!)
    if ring_fills:
        r_tris: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
        for ring_idx, ring_hex, r_alpha in ring_fills:
            if len(ring_idx) < 3:
                continue
            r_rgb = np.asarray(to_rgb(ring_hex), dtype=np.float32)
            verts = [scr_pts[k] for k in ring_idx]
            rcent = np.mean(verts, axis=0)
            n_vec = np.cross(verts[1] - verts[0], verts[2] - verts[0])
            n_len = float(np.linalg.norm(n_vec))
            if n_len > 1e-6:
                n_vec /= n_len
                if n_vec[2] < 0:
                    n_vec = -n_vec
                ndotl = max(0.0, float(np.dot(n_vec, key_dir)))
                lit_rgb = np.clip(r_rgb * (0.62 + 0.45 * ndotl), 0.0, 1.0).astype(np.float32)
            else:
                lit_rgb = r_rgb
            m = len(verts)
            for k in range(m):
                v_a, v_b = verts[k], verts[(k + 1) % m]
                z_avg = float((rcent[2] + v_a[2] + v_b[2]) / 3.0)
                r_tris.append((z_avg, rcent, v_a, v_b, lit_rgb, float(r_alpha)))
        for _, v0, v1, v2, lit_rgb, r_a in sorted(r_tris, key=lambda x: x[0]):
            _rasterize_triangle_translucent(img, zbuf, v0, v1, v2, lit_rgb, r_a, fresnel_glass=False)

    # 7. 3D Dashed Hydrogen / Coordination Bonds (depth-tested crisp rounded dashes!)
    if dashed_bonds:
        for i, j, d_hex in dashed_bonds:
            d_rgb = np.asarray(to_rgb(d_hex or ("#4FE3B8" if dark else "#0F766E")), dtype=np.float32)
            _draw_segment_aa(
                img, zbuf, scr_pts[i], scr_pts[j], d_rgb,
                alpha=0.95, width_px=d_w,
                z_bias=1.2, dashed=True, dash_px=d_on, gap_px=d_off,
            )

    # 8. Luminous Guest-Accessible Nanopore Spheres (MOF / Zeolite iconic cavity spheres!)
    if pore_spheres:
        # Sort back-to-front by screen z
        pore_items = []
        for p_center, p_rad, p_hex, p_alpha in pore_spheres:
            p_rot = (np.asarray(p_center, dtype=np.float64) - center) @ rot.T
            p_scr = to_screen(p_rot)
            p_r_px = float(p_rad) * float(_persp_factor(p_rot[2])) * scale
            pore_items.append((float(p_scr[2]), p_scr, p_r_px, np.asarray(to_rgb(p_hex), dtype=np.float32), float(p_alpha)))
        for _, p_scr, p_r_px, p_rgb, p_a in sorted(pore_items, key=lambda x: x[0]):
            _rasterize_translucent_sphere(img, zbuf, p_scr, p_r_px, p_rgb, p_a, key_dir=key_dir, dark=dark)

    # 9. Composite VESTA cut-glass directional-lit translucent coordination polyhedra
    if polyhedra:
        tri_items: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
        edge_items: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]] = []
        seen_edges: set[tuple[int, int]] = set()
        front_edges: set[tuple[int, int]] = set()
        for face_indices, face_hex, face_alpha in polyhedra:
            f_rgb = np.asarray(to_rgb(face_hex), dtype=np.float32)
            verts = [scr_pts[k] for k in face_indices]
            if len(verts) < 3:
                continue
            rv = rot_pts[list(face_indices)]
            facing = (not outward_faces) or float(np.cross(rv[1] - rv[0], rv[2] - rv[0])[2]) >= 0.0
            n_vec = np.cross(verts[1] - verts[0], verts[2] - verts[0])
            n_len = float(np.linalg.norm(n_vec))
            if n_len < 1e-6:
                continue
            n_vec /= n_len
            if n_vec[2] < 0:
                n_vec = -n_vec
            ndotl = max(0.0, float(np.dot(n_vec, key_dir)))
            ndotf = max(0.0, float(np.dot(n_vec, fill_dir)))
            facet_spec = 0.16 * (ndotl ** 5)
            lit_rgb = np.clip(f_rgb * (0.46 + 0.62 * ndotl + 0.14 * ndotf) + facet_spec, 0.0, 1.0).astype(np.float32)
            for k in range(1, len(verts) - 1):
                z_avg = float((verts[0][2] + verts[k][2] + verts[k + 1][2]) / 3.0)
                tri_items.append((z_avg, verts[0], verts[k], verts[k + 1], lit_rgb, float(face_alpha)))
            edge_rgb = np.clip(f_rgb * (0.46 if not dark else 1.44), 0.0, 1.0).astype(np.float32)
            m = len(face_indices)
            for k in range(m):
                a_i, b_i = int(face_indices[k]), int(face_indices[(k + 1) % m])
                ekey = (min(a_i, b_i), max(a_i, b_i))
                if facing:
                    front_edges.add(ekey)
                if ekey not in seen_edges:
                    seen_edges.add(ekey)
                    z_e = 0.5 * float(scr_pts[a_i][2] + scr_pts[b_i][2])
                    edge_items.append((z_e, scr_pts[a_i], scr_pts[b_i], edge_rgb, ekey))

        for _, v0, v1, v2, lit_rgb, f_alpha in sorted(tri_items, key=lambda x: x[0]):
            _rasterize_triangle_translucent(img, zbuf, v0, v1, v2, lit_rgb, f_alpha, fresnel_glass=True)
        for _, p0, p1, e_rgb, ekey in sorted(edge_items, key=lambda x: x[0]):
            front = ekey in front_edges
            _draw_segment_aa(img, zbuf, p0, p1, e_rgb, alpha=0.86 if front else 0.28,
                             width_px=edge_w if front else 0.8 * edge_w, z_bias=0.6)

    # 10. Crisp unit-cell dashed wireframe box (depth-tested)
    if cell_edges:
        cell_rgb = np.asarray(to_rgb("#64748B" if not dark else "#94A3B8"), dtype=np.float32)
        for p0_w, p1_w in cell_edges:
            p0_s = to_screen((np.asarray(p0_w, dtype=np.float64) - center) @ rot.T)
            p1_s = to_screen((np.asarray(p1_w, dtype=np.float64) - center) @ rot.T)
            _draw_segment_aa(
                img, zbuf, p0_s, p1_s, cell_rgb,
                alpha=0.72, width_px=cell_w,
                dashed=True, dash_px=d_on, gap_px=d_off,
            )

    # Composite over the background in place (no full-size temporaries).
    del zbuf, obj_mask
    alpha = img[..., 3:4]
    rgb = img[..., :3]
    rgb -= bg_rgb[None, None, :]
    rgb *= alpha
    rgb += bg_rgb[None, None, :]
    np.clip(rgb, 0.0, 1.0, out=rgb)
    rgb *= 255.0
    rgb += 0.5
    out_u8 = rgb.astype(np.uint8)
    del img
    if ss > 1:
        pil_im = Image.fromarray(out_u8, mode="RGB").resize((out_w, out_h), Image.Resampling.LANCZOS)
        return np.asarray(pil_im), rot
    return out_u8, rot

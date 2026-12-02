"""First Brillouin zone Wigner–Seitz polyhedron and k-path panel: ``matter.brillouin_zone``."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import FancyArrowPatch, Polygon
from mintfig._explain.core import PT_TO_MM

from ._core import (
    CLAIM_ALIASES,
    QUANTITY_LABELS,
    Fact,
    MatterCtx,
    as_2d,
    as_float,
    fail,
    matter_kind,
    matter_panel,
)
from ._style import (
    FAR_TIERS,
    WIDE_DIRS,
    Label,
    LabelPlacer,
    draw_label,
    text_arg,
)

__all__ = ["brillouin_zone"]

QUANTITY_LABELS.update(
    {
        "b1_norm": "Reciprocal vector |b1|",
        "b2_norm": "Reciprocal vector |b2|",
        "b3_norm": "Reciprocal vector |b3|",
        "bz_volume": "Brillouin zone volume",
        "bz_faces": "Brillouin zone faces",
        "k_path_length": "Total k-path length",
    }
)
CLAIM_ALIASES.update(
    {
        "b1_norm": ("|b1|", "b1", "reciprocal lattice"),
        "b2_norm": ("|b2|", "b2", "reciprocal lattice"),
        "b3_norm": ("|b3|", "b3", "reciprocal lattice"),
        "bz_volume": ("volume", "BZ volume", "Brillouin zone volume", "reciprocal volume"),
        "bz_faces": ("faces", "BZ faces", "facets"),
        "k_path_length": ("k-path length", "path length", "total path length"),
    }
)

_GREEK_KLABELS: dict[str, str] = {
    "gamma": "Γ",
    "\\gamma": "Γ",
    "sigma": "Σ",
    "\\sigma": "Σ",
    "delta": "Δ",
    "\\delta": "Δ",
    "lambda": "Λ",
    "\\lambda": "Λ",
}


def _norm_klabel(label: str) -> str:
    clean = label.strip()
    return _GREEK_KLABELS.get(clean.lower(), clean)


def _fmt_num(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}g}".replace("-", "\N{MINUS SIGN}")


# --------------------------------------------------------------------------- #
# Pure-NumPy LLL basis reduction & 3D Wigner-Seitz half-space intersection
# --------------------------------------------------------------------------- #


def _lll_reduce(basis: np.ndarray, delta: float = 0.75) -> np.ndarray:
    """3x3 LLL lattice basis reduction (row vectors) to guarantee short Voronoi neighbors."""
    b = np.array(basis, dtype=float, copy=True)
    n = b.shape[0]

    def _gram_schmidt(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ortho = np.zeros_like(mat)
        mu = np.zeros((n, n), dtype=float)
        for i in range(n):
            v = mat[i].copy()
            for j in range(i):
                denom = float(ortho[j] @ ortho[j])
                if denom > 1e-18:
                    mu[i, j] = float(mat[i] @ ortho[j]) / denom
                    v = v - mu[i, j] * ortho[j]
            ortho[i] = v
        return ortho, mu

    ortho, mu = _gram_schmidt(b)
    k = 1
    for _ in range(200):
        if k >= n:
            break
        for j in range(k - 1, -1, -1):
            if abs(mu[k, j]) > 0.5:
                b[k] = b[k] - round(float(mu[k, j])) * b[j]
                ortho, mu = _gram_schmidt(b)
        lhs = float(ortho[k] @ ortho[k])
        rhs = (delta - mu[k, k - 1] ** 2) * float(ortho[k - 1] @ ortho[k - 1])
        if lhs >= rhs - 1e-12:
            k += 1
        else:
            b[[k, k - 1]] = b[[k - 1, k]]
            ortho, mu = _gram_schmidt(b)
            k = max(k - 1, 1)
    return b


def _face_area_3d(pts: np.ndarray, normal: np.ndarray) -> float:
    if len(pts) < 3:
        return 0.0
    v0 = pts[0]
    e1 = pts[1:-1] - v0
    e2 = pts[2:] - v0
    cross = np.cross(e1, e2)
    return 0.5 * abs(float(np.sum(cross @ normal)))


def _dedup_ring(pts: list[np.ndarray], tol: float) -> np.ndarray:
    if not pts:
        return np.empty((0, 3), dtype=float)
    out = [pts[0]]
    for p in pts[1:]:
        if float(np.linalg.norm(p - out[-1])) > tol:
            out.append(p)
    if len(out) > 1 and float(np.linalg.norm(out[-1] - out[0])) <= tol:
        out.pop()
    return np.asarray(out, dtype=float) if out else np.empty((0, 3), dtype=float)


def _dedup_points(pts: list[np.ndarray], tol: float) -> np.ndarray:
    uniq: list[np.ndarray] = []
    for p in pts:
        if not any(float(np.linalg.norm(p - q)) <= tol for q in uniq):
            uniq.append(p)
    return np.asarray(uniq, dtype=float) if uniq else np.empty((0, 3), dtype=float)


def _cube_faces(r: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Six CCW-ordered faces of the bounding cube [-r, r]^3 with outward unit normals."""
    return [
        (np.array([[r, -r, -r], [r, r, -r], [r, r, r], [r, -r, r]], float), np.array([1.0, 0.0, 0.0])),
        (np.array([[-r, -r, -r], [-r, -r, r], [-r, r, r], [-r, r, -r]], float), np.array([-1.0, 0.0, 0.0])),
        (np.array([[-r, r, -r], [-r, r, r], [r, r, r], [r, r, -r]], float), np.array([0.0, 1.0, 0.0])),
        (np.array([[-r, -r, -r], [r, -r, -r], [r, -r, r], [-r, -r, r]], float), np.array([0.0, -1.0, 0.0])),
        (np.array([[-r, -r, r], [r, -r, r], [r, r, r], [-r, r, r]], float), np.array([0.0, 0.0, 1.0])),
        (np.array([[-r, -r, -r], [-r, r, -r], [r, r, -r], [r, -r, -r]], float), np.array([0.0, 0.0, -1.0])),
    ]


def _compute_wigner_seitz(recip_basis: np.ndarray) -> dict[str, Any]:
    """Compute the 1st Brillouin zone polyhedron purely in NumPy via half-space slicing.

    Returns dict with:
      - vertices: (V, 3) float ndarray
      - faces: list[list[int]] (CCW vertex indices per face)
      - normals: (F, 3) float ndarray (outward unit normal per face)
      - edges: list[tuple[int, int]] (unique undirected edges)
      - edge_faces: list[list[int]] (incident face indices per edge)
      - volume: float (polyhedron volume, matching |det(recip_basis)|)
    """
    b_red = _lll_reduce(recip_basis)
    b_lens = np.linalg.norm(b_red, axis=1)
    r_box = 0.8 * float(np.sum(b_lens))
    tol = 1e-8 * r_box
    merge_tol = 1e-6 * r_box
    area_tol = 1e-9 * (r_box**2)

    grid = np.array(
        [[i, j, k] for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3) if (i, j, k) != (0, 0, 0)],
        dtype=float,
    )
    g_vecs = grid @ b_red
    g_norms = np.linalg.norm(g_vecs, axis=1)
    order = np.argsort(g_norms)
    g_vecs = g_vecs[order]
    g_norms = g_norms[order]

    faces = _cube_faces(r_box)

    for g_vec, g_norm in zip(g_vecs, g_norms, strict=True):
        if g_norm < tol:
            continue
        u = g_vec / g_norm
        d = 0.5 * float(g_norm)

        all_verts = np.vstack([f[0] for f in faces])
        max_r = float(np.max(np.linalg.norm(all_verts, axis=1)))
        if d > max_r + tol:
            break
        if float(np.max(all_verts @ u)) <= d + tol:
            continue

        new_faces: list[tuple[np.ndarray, np.ndarray]] = []
        cap_pts: list[np.ndarray] = []

        for poly, normal in faces:
            dists = poly @ u - d
            if float(np.max(dists)) <= tol:
                new_faces.append((poly, normal))
                for p, dist in zip(poly, dists, strict=True):
                    if abs(float(dist)) <= tol:
                        cap_pts.append(p)
                continue
            if float(np.min(dists)) > tol:
                continue

            clipped: list[np.ndarray] = []
            m = len(poly)
            for idx in range(m):
                a, da = poly[idx], float(dists[idx])
                b, db = poly[(idx + 1) % m], float(dists[(idx + 1) % m])
                if da <= tol:
                    clipped.append(a)
                    if abs(da) <= tol:
                        cap_pts.append(a)
                if (da > tol and db < -tol) or (da < -tol and db > tol):
                    t = da / (da - db)
                    inter = a + t * (b - a)
                    clipped.append(inter)
                    cap_pts.append(inter)
            ring = _dedup_ring(clipped, merge_tol)
            if len(ring) >= 3 and _face_area_3d(ring, normal) > area_tol:
                new_faces.append((ring, normal))

        uniq_cap = _dedup_points(cap_pts, merge_tol)
        if len(uniq_cap) >= 3:
            center = uniq_cap.mean(axis=0)
            ref = np.array([1.0, 0.0, 0.0]) if abs(float(u[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
            e1 = np.cross(u, ref)
            e1 = e1 / float(np.linalg.norm(e1))
            e2 = np.cross(u, e1)
            rel = uniq_cap - center
            angles = np.arctan2(rel @ e2, rel @ e1)
            cap_ring = uniq_cap[np.argsort(angles)]
            if _face_area_3d(cap_ring, u) > area_tol:
                new_faces.append((cap_ring, u))

        faces = new_faces

    # Canonicalize shared vertices and extract undirected edges with incident faces.
    canon_verts: list[np.ndarray] = []

    def _vertex_id(pt: np.ndarray) -> int:
        for idx, existing in enumerate(canon_verts):
            if float(np.linalg.norm(pt - existing)) <= merge_tol:
                return idx
        canon_verts.append(pt.copy())
        return len(canon_verts) - 1

    face_indices: list[list[int]] = []
    face_normals: list[np.ndarray] = []
    for poly, normal in faces:
        ids: list[int] = []
        for pt in poly:
            vid = _vertex_id(pt)
            if not ids or ids[-1] != vid:
                ids.append(vid)
        if len(ids) > 1 and ids[0] == ids[-1]:
            ids.pop()
        if len(set(ids)) >= 3:
            face_indices.append(ids)
            face_normals.append(normal / float(np.linalg.norm(normal)))

    verts_arr = np.asarray(canon_verts, dtype=float)
    normals_arr = np.asarray(face_normals, dtype=float)

    # Exact volume by tetrahedral fan from origin (origin is strictly inside 1st BZ).
    vol = 0.0
    for f_ids in face_indices:
        v0 = verts_arr[f_ids[0]]
        for i in range(1, len(f_ids) - 1):
            v1 = verts_arr[f_ids[i]]
            v2 = verts_arr[f_ids[i + 1]]
            vol += abs(float(v0 @ np.cross(v1, v2))) / 6.0

    edge_map: dict[tuple[int, int], list[int]] = {}
    for fi, f_ids in enumerate(face_indices):
        m = len(f_ids)
        for i in range(m):
            a, b = f_ids[i], f_ids[(i + 1) % m]
            key = (a, b) if a < b else (b, a)
            edge_map.setdefault(key, []).append(fi)

    edges = sorted(edge_map)
    edge_faces = [edge_map[e] for e in edges]

    return {
        "vertices": verts_arr,
        "faces": face_indices,
        "normals": normals_arr,
        "edges": edges,
        "edge_faces": edge_faces,
        "volume": vol,
    }


def _camera_matrix(elev_deg: float, azim_deg: float) -> np.ndarray:
    """Orthonormal 3x3 camera basis: rows are (screen_x, screen_y, depth_toward_viewer)."""
    el = math.radians(elev_deg)
    az = math.radians(azim_deg)
    vz = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=float)
    vx = np.array([-math.sin(az), math.cos(az), 0.0], dtype=float)
    vy = np.cross(vz, vx)
    return np.vstack([vx, vy, vz])


# --------------------------------------------------------------------------- #
# Example and panel builder
# --------------------------------------------------------------------------- #


def _example_brillouin_zone() -> dict[str, Any]:
    """Primitive FCC Si lattice (a = 5.431 Å) with the standard Γ–X–W–K–Γ–L high-symmetry path."""
    a = 5.431
    h = 0.5 * a
    return {
        "cell": [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]],
        "k_path": [
            ("Γ", [0.0, 0.0, 0.0]),
            ("X", [0.5, 0.0, 0.5]),
            ("W", [0.5, 0.25, 0.75]),
            ("K", [0.375, 0.375, 0.75]),
            ("Γ", [0.0, 0.0, 0.0]),
            ("L", [0.5, 0.5, 0.5]),
        ],
        "view": (22.0, 34.0),
        "title": "FCC Si first Brillouin zone (truncated octahedron)",
    }


@matter_kind("brillouin_zone", positional=("cell",), example=_example_brillouin_zone)
def brillouin_zone(
    cell: Sequence[Sequence[float]],
    *,
    k_path: Sequence[tuple[str, Sequence[float]]] | None = None,
    segments: Sequence[Sequence[int]] | None = None,
    view: tuple[float, float] = (22.0, 34.0),
    elev: float | None = None,
    azim: float | None = None,
    show_axes: bool = True,
    title: str | None = None,
    height_mm: float = 68.0,
) -> Any:
    """First Brillouin zone Wigner–Seitz polyhedron in 2.5D projection with optional k-path.

    ``cell`` is the 3×3 real-space lattice matrix (rows ``a1, a2, a3`` in Å). The reciprocal
    lattice ``B = 2π (A⁻¹)ᵀ`` and its 1st Brillouin zone polyhedron are computed directly in
    NumPy. ``k_path`` is an optional list of ``(label, [u, v, w])`` high-symmetry points in
    fractional reciprocal coordinates; ``segments`` optionally groups point indices into
    discontinuous path segments (e.g. ``[[0, 1, 2], [3, 4]]``). ``view=(elev, azim)`` sets
    camera elevation and azimuth in degrees.
    """
    cell_arr = as_2d(cell, "cell", min_shape=(3, 3))
    if cell_arr.shape != (3, 3):
        fail(
            f"cell must have shape (3, 3), got {tuple(cell_arr.shape)}.",
            "Pass cell as three 3-component lattice vectors (rows in Å).",
        )
    det_real = float(np.linalg.det(cell_arr))
    if abs(det_real) < 1e-10:
        fail(
            "cell is singular (near-zero unit-cell volume).",
            "Pass three linearly independent lattice vectors in Å.",
        )

    if isinstance(view, (str, bytes, Mapping)) or not isinstance(view, Sequence) or len(view) != 2:
        fail("view must be an (elev, azim) pair in degrees.", "Pass view=(22.0, 34.0).")
    elev_deg = as_float(view[0] if elev is None else elev, "elev", minimum=-90.0, maximum=90.0)
    azim_deg = as_float(view[1] if azim is None else azim, "azim")

    if title is not None:
        text_arg(title, "title")
    height = as_float(height_mm, "height_mm", positive=True)

    recip = 2.0 * math.pi * np.linalg.inv(cell_arr).T
    b_norms = np.linalg.norm(recip, axis=1)
    bz = _compute_wigner_seitz(recip)

    # Validate optional k_path and segments.
    k_labels: list[str] = []
    k_frac: np.ndarray | None = None
    k_cart: np.ndarray | None = None
    seg_list: list[list[int]] = []

    if k_path is not None:
        if isinstance(k_path, (str, bytes, Mapping)) or not isinstance(k_path, Sequence) or not k_path:
            fail(
                "k_path must be a non-empty sequence of (label, [u, v, w]) high-symmetry points.",
                "Pass k_path=[('Γ', [0, 0, 0]), ('X', [0.5, 0, 0.5]), ...].",
            )
        fracs: list[list[float]] = []
        for i, item in enumerate(k_path):
            if isinstance(item, (str, bytes, Mapping)) or not isinstance(item, Sequence) or len(item) != 2:
                fail(
                    f"k_path[{i}] must be (label, [u, v, w]), got {item!r}.",
                    "Pass each k-point as a (label, 3-vector) pair in fractional reciprocal coordinates.",
                )
            lbl = _norm_klabel(text_arg(item[0], f"k_path[{i}] label"))
            coords = item[1]
            if isinstance(coords, (str, bytes, Mapping)) or not isinstance(coords, Sequence) or len(coords) != 3:
                fail(
                    f"k_path[{i}] coordinates must be a 3-element fractional vector, got {coords!r}.",
                    "Pass three finite numbers [u, v, w] for each high-symmetry k-point.",
                )
            fracs.append([as_float(c, f"k_path[{i}] coord") for c in coords])
            k_labels.append(lbl)
        k_frac = np.asarray(fracs, dtype=float)
        k_cart = k_frac @ recip

        if segments is not None:
            if isinstance(segments, (str, bytes, Mapping)) or not isinstance(segments, Sequence) or not segments:
                fail(
                    "segments must be a non-empty sequence of index sequences into k_path.",
                    "Pass segments=[[0, 1, 2], [3, 4]] for discontinuous path jumps.",
                )
            n_k = len(k_labels)
            for si, seg in enumerate(segments):
                if isinstance(seg, (str, bytes, Mapping)) or not isinstance(seg, Sequence) or len(seg) < 2:
                    fail(
                        f"segments[{si}] must contain at least two k_path indices.",
                        "Pass each segment as at least two indices, e.g. [0, 1, 2].",
                    )
                idxs: list[int] = []
                for idx_raw in seg:
                    if isinstance(idx_raw, bool) or not isinstance(idx_raw, (int, np.integer)):
                        fail(
                            f"segments[{si}] contains non-integer index {idx_raw!r}.",
                            f"Use integer indices 0 to {n_k - 1}.",
                        )
                    idx_i = int(idx_raw)
                    if not 0 <= idx_i < n_k:
                        fail(
                            f"segments[{si}] index {idx_i} is out of range for k_path of length {n_k}.",
                            f"Use integer indices 0 to {n_k - 1}.",
                        )
                    idxs.append(idx_i)
                seg_list.append(idxs)
        elif len(k_labels) >= 2:
            seg_list = [list(range(len(k_labels)))]
    elif segments is not None:
        fail(
            "segments= requires k_path=.",
            "Pass k_path=[('Γ', [0, 0, 0]), ...] alongside segments=, or omit segments=.",
        )

    path_length: float | None = None
    if k_cart is not None and seg_list:
        total_len = 0.0
        for seg in seg_list:
            for a_i, b_i in itertools.pairwise(seg):
                total_len += float(np.linalg.norm(k_cart[b_i] - k_cart[a_i]))
        path_length = total_len

    # ---- facts ------------------------------------------------------------------------
    n_faces = len(bz["faces"])
    bz_vol = float(bz["volume"])
    fact_list: list[Fact] = [
        Fact(
            "b1_norm",
            round(float(b_norms[0]), 4),
            "Å^-1",
            method="reciprocal lattice vector magnitude |b1|",
            text=f"|b1| = {_fmt_num(float(b_norms[0]))} Å⁻¹",
        ),
        Fact(
            "b2_norm",
            round(float(b_norms[1]), 4),
            "Å^-1",
            method="reciprocal lattice vector magnitude |b2|",
            text=f"|b2| = {_fmt_num(float(b_norms[1]))} Å⁻¹",
        ),
        Fact(
            "b3_norm",
            round(float(b_norms[2]), 4),
            "Å^-1",
            method="reciprocal lattice vector magnitude |b3|",
            text=f"|b3| = {_fmt_num(float(b_norms[2]))} Å⁻¹",
        ),
        Fact(
            "bz_volume",
            round(bz_vol, 4),
            "Å^-3",
            method="Wigner–Seitz polyhedron volume (2π)³ / V",
            text=f"1st Brillouin zone volume: {_fmt_num(bz_vol)} Å⁻³",
        ),
        Fact(
            "bz_faces",
            n_faces,
            method="Bragg-plane facets enclosing the 1st BZ",
            text=f"1st Brillouin zone has {n_faces} faces, {len(bz['vertices'])} vertices, and {len(bz['edges'])} edges",
        ),
    ]
    if path_length is not None:
        seg_names = [
            "–".join(k_labels[idx] for idx in seg)
            for seg in seg_list
        ]
        path_desc = " | ".join(seg_names)
        fact_list.append(
            Fact(
                "k_path_length",
                round(path_length, 4),
                "Å^-1",
                item=path_desc,
                method="sum of reciprocal-space segment lengths",
                text=f"Total k-path length ({path_desc}): {_fmt_num(path_length)} Å⁻¹",
            )
        )

    # ---- drawing ------------------------------------------------------------------------
    def _draw(ax: Axes, m: MatterCtx) -> None:
        ax.set_facecolor(m.theme.background)
        ax.set_axis_off()
        m.refit(ax)
        w_mm, h_mm = m.axes_mm(ax)

        cam = _camera_matrix(elev_deg, azim_deg)
        verts_3d: np.ndarray = bz["vertices"]
        v_cam = verts_3d @ cam.T
        n_cam = bz["normals"] @ cam.T

        r_bz = float(np.max(np.linalg.norm(verts_3d, axis=1)))
        axis_len = 1.06 * r_bz
        b_dirs = recip / np.maximum(b_norms[:, None], 1e-12)
        axes_tips_3d = b_dirs * axis_len
        axes_tips_cam = axes_tips_3d @ cam.T

        k_cam = (k_cart @ cam.T) if k_cart is not None else np.empty((0, 3), dtype=float)

        # Compute equal-aspect data limits filling the plot box with label margin.
        pts_2d = [v_cam[:, :2]]
        if show_axes:
            pts_2d.append(axes_tips_cam[:, :2])
        if len(k_cam):
            pts_2d.append(k_cam[:, :2])
        all_2d = np.vstack(pts_2d)
        x_min, y_min = float(all_2d[:, 0].min()), float(all_2d[:, 1].min())
        x_max, y_max = float(all_2d[:, 0].max()), float(all_2d[:, 1].max())
        cx, cy = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)
        span_x = max(x_max - x_min, 1e-6)
        span_y = max(y_max - y_min, 1e-6)

        margin_mm = 2.6 * m.annot_pt * PT_TO_MM
        usable_w = max(w_mm - 2.0 * margin_mm, 0.45 * w_mm)
        usable_h = max(h_mm - 2.0 * margin_mm, 0.45 * h_mm)
        per_mm = max(span_x / usable_w, span_y / usable_h)
        ax.set_xlim(cx - 0.5 * per_mm * w_mm, cx + 0.5 * per_mm * w_mm)
        ax.set_ylim(cy - 0.5 * per_mm * h_mm, cy + 0.5 * per_mm * h_mm)

        accent = m.accent(0)
        path_col = m.accent(1) if len(m.theme.accent_colors or ()) > 1 else m.accent(0)
        ink = m.theme.ink
        muted = m.theme.muted

        # 1. Back (hidden) edges: both incident faces point away from the viewer.
        front_face_mask = n_cam[:, 2] > 1e-6
        front_edge_xy: list[tuple[np.ndarray, np.ndarray]] = []
        back_edge_xy: list[tuple[np.ndarray, np.ndarray]] = []
        for (i, j), inc in zip(bz["edges"], bz["edge_faces"], strict=True):
            is_front = any(bool(front_face_mask[fi]) for fi in inc)
            xs_e = np.array([v_cam[i, 0], v_cam[j, 0]], dtype=float)
            ys_e = np.array([v_cam[i, 1], v_cam[j, 1]], dtype=float)
            if is_front:
                front_edge_xy.append((xs_e, ys_e))
            else:
                back_edge_xy.append((xs_e, ys_e))
                ax.plot(xs_e, ys_e, color=muted, lw=m.lw(0.75), ls=(0, (3.2, 2.2)), alpha=0.55, zorder=2)

        # 2. Translucent depth-shaded front faces (sorted back-to-front).
        front_faces = [fi for fi in range(n_faces) if front_face_mask[fi]]
        front_faces.sort(key=lambda fi: float(np.mean(v_cam[bz["faces"][fi], 2])))
        for fi in front_faces:
            f_xy = v_cam[bz["faces"][fi], :2]
            nz = max(0.0, float(n_cam[fi, 2]))
            alpha_f = (0.09 + 0.11 * nz) if m.dark else (0.05 + 0.08 * nz)
            ax.add_patch(Polygon(f_xy, closed=True, facecolor=accent, edgecolor="none", alpha=alpha_f, zorder=3))

        # 3. Reciprocal basis vectors b1, b2, b3 from the origin.
        if show_axes:
            for tip in axes_tips_cam:
                arr = FancyArrowPatch(
                    (0.0, 0.0),
                    (float(tip[0]), float(tip[1])),
                    arrowstyle="-|>",
                    mutation_scale=m.ms(6.5),
                    linewidth=m.lw(0.85),
                    color=muted,
                    alpha=0.82,
                    zorder=4,
                )
                ax.add_patch(arr)

        # 4. Crisp front edges.
        for xs_e, ys_e in front_edge_xy:
            ax.plot(xs_e, ys_e, color=ink, lw=m.lw(1.15), solid_capstyle="round", zorder=5)

        # 5. High-symmetry k-path segments and points.
        if len(k_cam):
            for seg in seg_list:
                ax.plot(
                    k_cam[seg, 0],
                    k_cam[seg, 1],
                    color=path_col,
                    lw=m.lw(1.8),
                    solid_capstyle="round",
                    solid_joinstyle="round",
                    zorder=7,
                )
            ax.plot(
                k_cam[:, 0],
                k_cam[:, 1],
                "o",
                ms=m.ms(5.5),
                color=path_col,
                mec=m.theme.background,
                mew=m.lw(0.8),
                zorder=8,
            )

        # 6. Non-overlapping label placement (k-points first, basis vectors optional second).
        place = LabelPlacer(ax, m, m.annot_pt, margin_mm=0.6)
        r_pt = m.ms(5.5) * PT_TO_MM / 2.0
        if len(k_cam):
            place.add_points(k_cam[:, 0], k_cam[:, 1], r_pt + 0.25)
            for seg in seg_list:
                place.add_line(k_cam[seg, 0], k_cam[seg, 1], m.lw(1.8) * PT_TO_MM / 2.0 + 0.35)
        for xs_e, ys_e in front_edge_xy:
            place.add_line(xs_e, ys_e, m.lw(1.15) * PT_TO_MM / 2.0 + 0.35)
        for xs_e, ys_e in back_edge_xy:
            place.add_line(xs_e, ys_e, m.lw(0.75) * PT_TO_MM / 2.0 + 0.35)
        if show_axes:
            for tip in axes_tips_cam:
                place.add_line([0.0, float(tip[0])], [0.0, float(tip[1])], m.lw(0.85) * PT_TO_MM / 2.0 + 0.35)

        # Deduplicate coincident high-symmetry points (e.g. Γ visited twice) for clean labelling.
        seen_k: list[np.ndarray] = []
        unique_k: list[tuple[int, str, float, float]] = []
        for idx, lbl in enumerate(k_labels):
            p3 = k_cart[idx] if k_cart is not None else np.zeros(3)
            if any(float(np.linalg.norm(p3 - q)) <= 1e-6 * r_bz for q in seen_k):
                continue
            seen_k.append(p3)
            unique_k.append((idx, lbl, float(k_cam[idx, 0]), float(k_cam[idx, 1])))

        k_text_col = m.ctx.text_color(path_col)
        bz_tiers = (*FAR_TIERS, 9.5, 12.0)
        for _idx, lbl, kx, ky in unique_k:
            # Prefer radial outward direction from the BZ center.
            prefs = _radial_prefs(kx - cx, ky - cy)
            spot = place.place(
                Label(kx, ky, m.chem(lbl), k_text_col, "bold", prefs, r_pt + 1.0, optional=False),
                tiers=bz_tiers,
            )
            if spot is not None and spot.clear:
                draw_label(ax, m, spot, m.annot_pt, shrink_pt=m.ms(5.5) / 2.0 + 0.8)
            elif spot is not None:
                # Try fine_pt before falling back so interior labels clear all edges.
                fine_place = LabelPlacer(ax, m, m.fine_pt, margin_mm=0.6)
                fine_place.pts, fine_place.boxes = place.pts, place.boxes
                fspot = fine_place.place(
                    Label(kx, ky, m.chem(lbl), k_text_col, "bold", prefs, r_pt + 1.0, optional=True),
                    tiers=bz_tiers,
                )
                if fspot is not None:
                    draw_label(ax, m, fspot, m.fine_pt, shrink_pt=m.ms(5.5) / 2.0 + 0.8)
                    place.pts, place.boxes = fine_place.pts, fine_place.boxes
                else:
                    draw_label(ax, m, spot, m.annot_pt, shrink_pt=m.ms(5.5) / 2.0 + 0.8)

        if show_axes:
            axis_pt = m.fine_pt
            axis_place = LabelPlacer(ax, m, axis_pt, margin_mm=0.55)
            axis_place.pts, axis_place.boxes = place.pts, place.boxes
            axis_tiers = (1.0, 1.7, 2.6, 3.8, 5.4, 7.5, 10.0)
            for bi, tip in enumerate(axes_tips_cam, start=1):
                tx, ty = float(tip[0]), float(tip[1])
                prefs = _radial_prefs(tx, ty)
                lbl_txt = m.chem(f"b_{bi}")
                # Try close outside the arrow tip without a leader first.
                spot = None
                tip_norm = math.hypot(tx, ty)
                if tip_norm > 1e-6:
                    ux, uy = tx / tip_norm, ty / tip_norm
                    for d_mm in (1.2, 1.9, 2.7):
                        cand_spot = axis_place.try_offset(
                            Label(tx, ty, lbl_txt, muted, "normal", prefs, 1.2, optional=True, leaders=False),
                            ux * d_mm,
                            uy * d_mm,
                        )
                        if cand_spot is not None:
                            spot = cand_spot
                            break
                if spot is None:
                    spot = axis_place.place(
                        Label(tx, ty, lbl_txt, muted, "normal", prefs, 1.0, optional=True, leaders=False),
                        tiers=(1.0, 1.6),
                    )
                if spot is None:
                    spot = axis_place.place(
                        Label(tx, ty, lbl_txt, muted, "normal", prefs, 1.0, optional=True, leaders=True),
                        tiers=axis_tiers,
                    )
                if spot is not None and spot.clear:
                    draw_label(ax, m, spot, axis_pt, shrink_pt=m.lw(0.85) + 0.6)
                    place.pts, place.boxes = axis_place.pts, axis_place.boxes

    note_parts = ["solid: front BZ edges; dashed: back edges"]
    if show_axes:
        note_parts.append("arrows: reciprocal basis b1, b2, b3")
    if k_cart is not None:
        note_parts.append("highlighted path: high-symmetry k-path")

    panel_data = {
        "cell": cell_arr,
        "reciprocal_cell": recip,
        "b_norms": b_norms,
        "bz_volume": bz_vol,
        "bz_vertices": bz["vertices"],
        "bz_faces": bz["faces"],
        "bz_edges": bz["edges"],
        "k_labels": k_labels,
        "k_frac": k_frac,
        "k_cart": k_cart,
        "segments": seg_list,
        "k_path_length": path_length,
        "view": (elev_deg, azim_deg),
    }
    return matter_panel(
        "brillouin_zone",
        _draw,
        title=title or "First Brillouin zone",
        label="Reciprocal space",
        unit="Å^-1",
        height_mm=height,
        describe=f"First Brillouin zone ({n_faces} faces, volume {_fmt_num(bz_vol)} Å⁻³)",
        facts=fact_list,
        measure_note="; ".join(note_parts),
        data=panel_data,
        stretch=True,
    )


def _radial_prefs(dx: float, dy: float) -> tuple[str, ...]:
    """Order label placement directions radially outward from (0, 0)."""
    if math.hypot(dx, dy) < 1e-6:
        return WIDE_DIRS
    ang = math.degrees(math.atan2(dy, dx))
    if -22.5 <= ang < 22.5:
        first = ("right", "above_right", "below_right", "right_up", "right_down")
    elif 22.5 <= ang < 67.5:
        first = ("above_right", "right", "above", "right_up")
    elif 67.5 <= ang < 112.5:
        first = ("above", "above_right", "above_left")
    elif 112.5 <= ang < 157.5:
        first = ("above_left", "left", "above", "left_up")
    elif ang >= 157.5 or ang < -157.5:
        first = ("left", "above_left", "below_left", "left_up", "left_down")
    elif -157.5 <= ang < -112.5:
        first = ("below_left", "left", "below", "left_down")
    elif -112.5 <= ang < -67.5:
        first = ("below", "below_right", "below_left")
    else:
        first = ("below_right", "right", "below", "right_down")
    return tuple(dict.fromkeys((*first, *WIDE_DIRS)))

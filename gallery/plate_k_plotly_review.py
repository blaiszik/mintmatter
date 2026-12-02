"""Plate K, Plotly reviewer plates: ``pymatviz``-style Plotly figures audited and repaired.

Demonstrates ``mm.review(..., fixed=True)`` on duck-typed Plotly ``go.Figure`` objects
with zero dependency on ``plotly``, ``kaleido``, or ``pymatviz``:

1. ``plate_k_plotly_parity_review.png``: single-panel MLIP parity scatter with a ``Jet``
   rainbow colour bar, stretched non-square axes, raw ``E_f`` markup, a missing y-axis unit,
   and an ``R²``-only annotation without ``n``. ``mm.fix`` replaces ``Jet`` with ``Viridis``
   and squares the limits + 1:1 ``scaleanchor`` on a deep copy (caller's figure untouched),
   leaving human-knowledge findings clearly listed.
2. ``plate_k_plotly_multi_review.png``: two-subplot ``make_subplots`` figure pairing an XRD
   pattern missing its X-ray wavelength (left) with a ``Jet``/non-square MLIP parity plot
   (right), showing per-subplot marker anchoring and targeted repair of subplot 1 only.

All data are synthetic (generated below with fixed seeds).

    PYTHONPATH=src:../mintfig/src ../mintfig/.venv/bin/python gallery/plate_k_plotly_review.py
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
from mintfig.specs import JOURNALS
from mintmatter.review import review

OUT = Path(__file__).resolve().parent / "output"


class PlotlyFigure:
    """Zero-dependency duck-typed ``plotly.graph_objects.Figure`` container."""

    def __init__(self, data: list[dict[str, Any]], layout: dict[str, Any]) -> None:
        self.data: list[dict[str, Any]] = copy.deepcopy(data)
        self.layout: dict[str, Any] = copy.deepcopy(layout)

    def to_dict(self) -> dict[str, Any]:
        return {"data": copy.deepcopy(self.data), "layout": copy.deepcopy(self.layout)}

    def update_layout(self, **kwargs: Any) -> PlotlyFigure:
        self.layout.update(kwargs)
        return self

    def update_xaxes(self, **kwargs: Any) -> PlotlyFigure:
        keys = [k for k in self.layout if k.startswith("xaxis")] or ["xaxis"]
        for k in keys:
            self.layout.setdefault(k, {}).update(kwargs)
        return self

    def update_yaxes(self, **kwargs: Any) -> PlotlyFigure:
        keys = [k for k in self.layout if k.startswith("yaxis")] or ["yaxis"]
        for k in keys:
            self.layout.setdefault(k, {}).update(kwargs)
        return self

    def update_coloraxes(self, **kwargs: Any) -> PlotlyFigure:
        keys = [k for k in self.layout if k.startswith("coloraxis")] or ["coloraxis"]
        for k in keys:
            self.layout.setdefault(k, {}).update(kwargs)
        return self

    def update_traces(self, **kwargs: Any) -> PlotlyFigure:
        for tr in self.data:
            tr.update(kwargs)
        return self


def build_submitted_parity(seed: int = 42) -> PlotlyFigure:
    """Defective single-panel ``pymatviz`` parity plot (synthetic formation energies)."""
    rng = np.random.default_rng(seed)
    e_dft = np.sort(rng.uniform(-3.2, 0.3, 40))
    e_pred = e_dft + rng.normal(0.0, 0.09, e_dft.size)
    abs_err = np.abs(e_pred - e_dft)
    r2 = float(1.0 - np.sum((e_pred - e_dft) ** 2) / np.sum((e_dft - e_dft.mean()) ** 2))

    return PlotlyFigure(
        data=[
            {
                "type": "scattergl",
                "mode": "markers",
                "x": e_dft.round(4).tolist(),
                "y": e_pred.round(4).tolist(),
                "name": "MLIP",
                "marker": {
                    "color": abs_err.round(4).tolist(),
                    "colorscale": "Jet",
                    "colorbar": {"title": "|ΔE| (eV/atom)"},
                },
            }
        ],
        layout={
            "title": "MLIP formation-energy parity",
            "xaxis": {"title": "DFT E_f (eV/atom)", "range": [-3.5, 0.5]},
            "yaxis": {"title": "MLIP predicted energy", "range": [-4.2, 1.2]},
            "shapes": [
                {"type": "line", "x0": -3.5, "x1": 0.5, "y0": -3.5, "y1": 0.5, "line": {"dash": "dash"}}
            ],
            "annotations": [
                {"text": f"R<sup>2</sup> = {r2:.3f}", "xref": "paper", "yref": "paper", "x": 0.05, "y": 0.95}
            ],
            "width": 700,
            "height": 450,
            "font": {"size": 12},
        },
    )


def build_submitted_multi_subplot(seed: int = 17) -> PlotlyFigure:
    """Two-subplot ``pymatviz`` figure: XRD missing wavelength (left) + defective parity (right)."""
    rng = np.random.default_rng(seed)
    e_dft = np.sort(rng.uniform(-3.1, 0.3, 36))
    e_pred = e_dft + rng.normal(0.0, 0.08, e_dft.size)
    abs_err = np.abs(e_pred - e_dft)
    r2 = float(1.0 - np.sum((e_pred - e_dft) ** 2) / np.sum((e_dft - e_dft.mean()) ** 2))

    # Synthetic cubic MgO reflections (Cu Kα positions, intentionally unstated on the axis)
    xrd_2theta = [36.9, 42.9, 62.3, 74.7, 78.6]
    xrd_int = [12.0, 100.0, 52.0, 5.0, 15.0]

    return PlotlyFigure(
        data=[
            {
                "type": "bar",
                "x": xrd_2theta,
                "y": xrd_int,
                "xaxis": "x",
                "yaxis": "y",
                "name": "MgO",
            },
            {
                "type": "scattergl",
                "mode": "markers",
                "x": e_dft.round(4).tolist(),
                "y": e_pred.round(4).tolist(),
                "xaxis": "x2",
                "yaxis": "y2",
                "name": "MACE",
                "marker": {
                    "color": abs_err.round(4).tolist(),
                    "colorscale": "Jet",
                    "colorbar": {"title": "|ΔE| (eV/atom)"},
                },
            },
        ],
        layout={
            "title": "MgO diffraction and MACE formation-energy parity",
            "font": {"size": 16},
            "xaxis": {"title": "2&theta; (deg)", "domain": [0.0, 0.44]},
            "yaxis": {"title": "Intensity (a.u.)", "domain": [0.0, 1.0]},
            "xaxis2": {"title": "DFT formation energy (eV/atom)", "range": [-3.5, 0.5], "domain": [0.56, 1.0]},
            "yaxis2": {"title": "Predicted formation energy (eV/atom)", "range": [-4.2, 1.2], "domain": [0.0, 1.0]},
            "shapes": [
                {
                    "type": "line",
                    "xref": "x2",
                    "yref": "y2",
                    "x0": -3.5,
                    "x1": 0.5,
                    "y0": -3.5,
                    "y1": 0.5,
                    "line": {"dash": "dash"},
                }
            ],
            "annotations": [
                {"text": "MgO XRD Pattern", "xref": "paper", "yref": "paper", "x": 0.22, "y": 1.02, "showarrow": False},
                {"text": "MACE Parity", "xref": "paper", "yref": "paper", "x": 0.78, "y": 1.02, "showarrow": False},
                {"text": f"R<sup>2</sup> = {r2:.3f}", "xref": "x2 domain", "yref": "y2 domain", "x": 0.05, "y": 0.95},
            ],
            "width": 960,
            "height": 440,
        },
    )


def main(argv: list[str] | None = None) -> int:
    out_dir = Path(argv[0]) if argv else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    width = JOURNALS["science"].widths_mm["full"]

    parity = build_submitted_parity()
    parity_out = out_dir / "plate_k_plotly_parity_review.png"
    res_p = review(parity, fixed=True, width_mm=width, out=parity_out)
    assert res_p["ship"] is False
    assert res_p["fixed"]["ship"] is True
    assert res_p["sheet"]["ship"] is True
    assert not any(m["covers_data"] for m in res_p["markers"])

    multi = build_submitted_multi_subplot()
    multi_out = out_dir / "plate_k_plotly_multi_review.png"
    res_m = review(multi, fixed=True, width_mm=width, out=multi_out)
    assert res_m["ship"] is False
    assert res_m["fixed"]["ship"] is True
    assert res_m["sheet"]["ship"] is True
    assert not any(m["covers_data"] for m in res_m["markers"])

    for label, res in (("plate_k_plotly_parity_review.png", res_p), ("plate_k_plotly_multi_review.png", res_m)):
        fx = res["fixed"]
        w_mm, h_mm = res["size_mm"]
        changed = ", ".join(f"{c['rule']} (axes {c['axes']})" for c in fx["changed"])
        needs = ", ".join(g["rule"] for g in fx["needs_human"])
        print(f"{label}: {w_mm:.1f} x {h_mm:.1f} mm | repaired: [{changed}] | needs_human: [{needs}] | sheet_ship={res['sheet']['ship']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Journal profiles, ``render()`` at a journal's exact column width, and ``Manuscript``.

Profiles name a canonical key of :data:`mintfig.specs.JOURNALS` (``nature``, ``science``,
``acs``, ``wiley``, ``rsc``, ``aps``); the spec is looked up when a figure is rendered,
so geometry, type scale and panel-tag style come from mintfig. Aliases such as ``jacs``,
``adv_mater`` or ``prb`` resolve to those keys.

Manuscript mode is what a journal receives: a white ground, panel tags and content only,
and a legend written the journal's way ("a, Title. Encoding." for Nature, "(a) ..." for
ACS, APS and RSC, "(A) ..." for Science, "a) ..." for Wiley), in which each panel's title
and measure line appear once.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import mintfig as mint
from mintfig._explain.core import ExplainError
from mintfig.specs import JournalSpec

from ._text import chem
from .slides import SLIDE_ALIASES, SLIDE_TARGETS, slide_target

__all__ = [
    "JOURNAL_ALIASES",
    "MANUSCRIPT_STYLE",
    "MATTER_JOURNALS",
    "JournalProfile",
    "Manuscript",
    "caption_for",
    "get_journal",
    "panel_legend",
    "panel_legends",
    "render",
]

TagFormat = Literal["lower", "upper", "paren_lower", "paren_upper"]
LegendKeys = Literal["comma", "paren", "close"]

#: The ground a manuscript figure is printed on unless ``style=`` says otherwise: white,
#: as ``mint.pub.to_publication`` uses, whatever the journal's screen style.
MANUSCRIPT_STYLE = "mintfig"


@dataclass(frozen=True)
class JournalProfile:
    """A publisher's default surface style plus its mintfig spec, looked up by ``name``.

    ``legend_keys`` is how the journal's figure legends name panels: ``"comma"`` (Nature:
    "a, ..."), ``"paren"`` (Science, ACS, APS, RSC: "(a) ...", case from the spec) or
    ``"close"`` (Wiley: "a) ..."); ``None`` follows the spec's panel-tag style.
    """

    name: str
    display_name: str
    default_style: str
    default_dpi: int = 600
    notes: str = ""
    legend_keys: LegendKeys | None = None

    @property
    def spec(self) -> JournalSpec:
        """The :class:`mintfig.specs.JournalSpec` for this journal (resolved on use)."""
        from mintfig.specs import JOURNALS

        spec = JOURNALS.get(self.name)
        if spec is None:
            raise ExplainError(
                f"mintfig {mint.__version__} has no {self.name!r} journal spec.",
                fix_hint=f"Upgrade mintfig to a release whose mintfig.specs.JOURNALS has {self.name!r}, "
                f"or pass one of: {', '.join(sorted(JOURNALS))}.",
                rule="unknown_journal",
            )
        return spec

    @property
    def tag_format(self) -> TagFormat:
        spec = self.spec
        upper = spec.panel_label_case == "upper"
        if getattr(spec, "panel_label_style", "plain") == "paren":
            return "paren_upper" if upper else "paren_lower"
        return "upper" if upper else "lower"


MATTER_JOURNALS: dict[str, JournalProfile] = {
    "nature": JournalProfile(
        "nature",
        "Nature Portfolio (Nature, Nature Materials, Nature Energy, Nature Catalysis)",
        default_style="prism",
        default_dpi=500,
        legend_keys="comma",
    ),
    "science": JournalProfile("science", "Science (AAAS)", default_style="paper", legend_keys="paren"),
    "acs": JournalProfile(
        "acs", "ACS (JACS, Chem. Mater., ACS Nano)", default_style="monograph", legend_keys="paren"
    ),
    "wiley": JournalProfile(
        "wiley", "Wiley (Adv. Mater., Angew. Chem.)", default_style="folio", legend_keys="close"
    ),
    "rsc": JournalProfile(
        "rsc", "Royal Society of Chemistry (EES, Chem. Sci.)", default_style="nordic", legend_keys="paren"
    ),
    "aps": JournalProfile(
        "aps", "APS (Phys. Rev. Lett., PRB, PRX, PRA, PRD)", default_style="editorial", legend_keys="paren"
    ),
    "aas": JournalProfile(
        "aas", "AAS Journals (ApJ, ApJL, ApJS, AJ)", default_style="editorial", legend_keys="paren"
    ),
    "mnras": JournalProfile(
        "mnras", "MNRAS (Monthly Notices of the RAS)", default_style="paper", legend_keys="paren"
    ),
    "aip": JournalProfile(
        "aip", "AIP Publishing (APL, JAP, JCP)", default_style="monograph", legend_keys="paren"
    ),
}

JOURNAL_ALIASES: dict[str, str] = {
    "nature_materials": "nature",
    "nature_energy": "nature",
    "nature_catalysis": "nature",
    "nature_physics": "nature",
    "nature_astronomy": "nature",
    "npg": "nature",
    "jacs": "acs",
    "chem_mater": "acs",
    "acs_nano": "acs",
    "adv_mater": "wiley",
    "angew": "wiley",
    "am": "wiley",
    "ees": "rsc",
    "chem_sci": "rsc",
    "prb": "aps",
    "prl": "aps",
    "pra": "aps",
    "prc": "aps",
    "prd": "aps",
    "pre": "aps",
    "prx": "aps",
    "rmp": "aps",
    "apj": "aas",
    "apjl": "aas",
    "apjs": "aas",
    "aj": "aas",
    "psj": "aas",
    "apl": "aip",
    "jap": "aip",
    "jcp": "aip",
    "rsi": "aip",
    **SLIDE_ALIASES,
}


def get_journal(name: str | JournalSpec) -> JournalProfile:
    """Resolve a journal name, alias (``jacs``, ``adv_mater``, ``prb`` ...) or spec.

    Any other key of :data:`mintfig.specs.JOURNALS` (``cell``, ``pnas`` ...) is accepted
    with the ``folio`` style.
    """
    from mintfig.specs import JOURNALS

    if isinstance(name, JournalSpec):
        prof = MATTER_JOURNALS.get(name.name)
        if prof is not None and (JOURNALS.get(name.name) is name or slide_target(name) is not None):
            return prof
        return _SpecProfile(name.name, name.display_name, default_style="folio", fixed=name)
    if not isinstance(name, str):
        raise ExplainError(
            f"journal= must be a journal name, got {type(name).__name__}.",
            fix_hint=f"Use one of: {', '.join(_valid_names())}.",
            rule="unknown_journal",
        )
    key = name.strip().lower().replace("-", "_").replace(" ", "_").replace(".", "")
    key = JOURNAL_ALIASES.get(key, key)
    if key in MATTER_JOURNALS:
        return MATTER_JOURNALS[key]
    if key in JOURNALS and key != "screen":
        return JournalProfile(key, JOURNALS[key].display_name, default_style="folio")
    raise ExplainError(
        f"Unknown journal {name!r}.",
        fix_hint=f"Use one of: {', '.join(_valid_names())}.",
        rule="unknown_journal",
    )


@dataclass(frozen=True)
class _SpecProfile(JournalProfile):
    """A profile around a caller-supplied ``JournalSpec``."""

    fixed: JournalSpec | None = None

    @property
    def spec(self) -> JournalSpec:  # type: ignore[override]
        assert self.fixed is not None
        return self.fixed


# Slide targets (mintmatter.slides): a JournalSpec built here, not a mintfig journal; the
# default ground is white (style="obsidian" for the dark version).
MATTER_JOURNALS.update({
    name: _SpecProfile(name, t.display_name, default_style="mintfig", default_dpi=t.spec.dpi_combo,
                       notes="Regions two_thirds (default; = double), half (= single), third, full.", fixed=t.spec)
    for name, t in SLIDE_TARGETS.items()
})


def _valid_names() -> list[str]:
    from mintfig.specs import JOURNALS

    names = set(MATTER_JOURNALS) | set(JOURNAL_ALIASES) | (set(JOURNALS) - {"screen"})
    return sorted(names)


def _apply_tag_case(fig: Any, spec: JournalSpec) -> None:
    """Upper-case journals (Science) draw panel tags ``A``/``(A)``; mintfig draws ``a``."""
    if spec.panel_label_case != "upper":
        return
    for txt in fig.texts:
        if getattr(txt, "_mintfig_panel_label", False):
            txt.set_text(txt.get_text().upper())


#: mintfig checks about reading a figure in a chat window, which a manuscript figure is not.
_CHAT_ONLY_RULES = frozenset({"many_panels"})


class Manuscript:
    """A journal figure with panel tags only; the takeaway lives in :attr:`caption`.

    ``fig`` is the exact-width figure; ``explanation`` the :class:`mintfig.Explanation`
    it was built from (its facts, issues and spec).
    """

    def __init__(self, explanation: mint.Explanation, spec: JournalSpec, caption: str) -> None:
        self.explanation = explanation
        self.fig = explanation.fig
        self.spec = spec
        self.caption = caption
        self._audit: dict[str, Any] | None = None

    @property
    def width_mm(self) -> float:
        return float(self.fig.get_figwidth()) * 25.4

    @property
    def height_mm(self) -> float:
        return float(self.fig.get_figheight()) * 25.4

    def save(self, path: str | Path, *, dpi: int | None = None) -> Path:
        """Write the figure (PDF, SVG, PNG, TIFF by suffix) at its exact millimetre size."""
        from mintfig.export import save_figure

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with self.explanation.theme.rc_context(self.spec):
            return save_figure(self.fig, out, spec=self.spec, dpi=dpi, lock_dimensions=True)

    def bundle(self, out_dir: str | Path, **kwargs: Any) -> Any:
        """Write the submission bundle (PDF, SVG, preview, ``caption.txt``, sidecar, report) and
        ``spec.json``, the figure's spec (``mint.load`` / ``mm.edit`` reopen it)."""
        from mintfig.bundle import bundle_figure

        exp = self.explanation
        kwargs.setdefault("caption", self.caption)
        kwargs.setdefault("takeaway", exp.takeaway)
        kwargs.setdefault("takeaway_subtitle", exp.subtitle)
        with exp.theme.rc_context(self.spec):
            result = bundle_figure(self.fig, out_dir, journal=self.spec, **kwargs)
        # The panel spec, as an explain-mode bundle carries it, so the bundle reloads and edits.
        spec_path = Path(result.out_dir) / "spec.json"
        spec_path.write_text(json.dumps(exp.to_spec(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return result

    def preflight(self) -> Any:
        """mintfig's journal preflight on the manuscript figure."""
        from mintfig.preflight import preflight_figure

        with self.explanation.theme.rc_context(self.spec):
            return preflight_figure(self.fig, self.spec)

    def audit(self) -> dict[str, Any]:
        """:func:`mintmatter.check_matter` on the manuscript figure (computed once).

        Its ``ship`` is the one :meth:`summary` and the agent payload report.
        """
        if self._audit is None:
            from .audit import check_matter

            audit = dict(check_matter(self.explanation))
            # A journal figure is read on the page, not at a glance in a conversation; and a
            # measure dropped from a header because an axis label already states it is named.
            dropped = [i for i in audit.get("issues", []) if i.get("rule") in _CHAT_ONLY_RULES
                       or (i.get("rule") == "measure_unnamed" and self._measure_on_axis(i.get("panel")))]
            if dropped:
                audit["issues"] = [i for i in audit["issues"] if not any(i is d for d in dropped)]
                if not audit.get("ship") and any(i.get("blocks_ship") for i in dropped):
                    audit["ship"] = not any(i.get("blocks_ship") for i in audit["issues"])
            self._audit = audit
        return self._audit

    def _measure_on_axis(self, key: Any) -> bool:
        """True when panel ``key``'s measure (label and unit) is an axis label of the figure."""
        from mintfig._explain.core import _measure_text

        panel = self.explanation.panels.get(key) if key is not None else None
        measure = _measure_text(getattr(panel, "label", None) or None, getattr(panel, "unit", None) or None)
        if not measure:
            return False
        want = " ".join(measure.split())
        return any(" ".join(str(t).split()) == want for ax in self.fig.axes for t in (ax.get_xlabel(), ax.get_ylabel()))

    def summary(self) -> dict[str, Any]:
        """The audit of the manuscript figure, with its size, mode and caption."""
        out = dict(self.audit())
        out["mode"] = "manuscript"
        out["journal"] = self.spec.name
        out["size_mm"] = [round(self.width_mm, 1), round(self.height_mm, 1)]
        out["caption"] = self.caption
        return out

    def __repr__(self) -> str:
        return f"<Manuscript {self.spec.name} {self.width_mm:.1f} x {self.height_mm:.1f} mm>"


def _legend_text(text: Any, kind: str) -> str:
    """Panel header text as a legend shows it: Unicode scripts, no markup, no final stop."""
    if not text:
        return ""
    out = " ".join(str(text).split())
    if kind.startswith("matter."):
        out = chem(out, "unicode")
    return out.strip().rstrip(".").strip()


def panel_legend(panel: Any) -> str:
    """One panel's legend entry: its title, then its encoding (the measure line), once.

    ``"Powder X-ray diffraction. Relative intensity (%); Cu Kα (λ = 1.5406 Å)"``. A
    measure line the title already contains is not repeated.
    """
    from mintfig._explain.core import _measure_text

    kind = str(getattr(panel, "kind", ""))
    title = _legend_text(getattr(panel, "title", None), kind)
    encoding = _measure_text(
        _legend_text(getattr(panel, "label", None), kind) or None,
        _legend_text(getattr(panel, "unit", None), kind) or None,
    ) or ""
    note = _legend_text(getattr(panel, "measure_note", None), kind)
    if note:
        encoding = f"{encoding}; {note}" if encoding else note
    if encoding and title and encoding.lower() in title.lower():
        encoding = ""
    if encoding[:1].islower():
        encoding = encoding[0].upper() + encoding[1:]
    if title and encoding:
        return f"{title}. {encoding}"
    return title or encoding


def panel_legends(exp: Any) -> dict[str, str]:
    """:func:`panel_legend` for every panel of ``exp``, by panel key (empty ones left out)."""
    out = {}
    for key, panel in getattr(exp, "panels", {}).items():
        text = panel_legend(panel)
        if text:
            out[str(key)] = text
    return out


#: Header fields a manuscript figure does not draw (they move into the legend). mintfig's
#: own kinds keep ``label``/``unit``: their measure line is the only statement of the axis.
_HEADER_FIELDS = ("title", "label", "unit", "measure_note")


def _axis_carries_measure(panel: Any) -> bool:
    """True when a mintfig kind draws its measure (label and unit) as an axis label itself
    (a histogram's x axis), so a manuscript header would only repeat it. Read from a
    probe render of the panel alone."""
    from mintfig._explain.core import _measure_text

    measure = _measure_text(getattr(panel, "label", None) or None, getattr(panel, "unit", None) or None)
    if not measure:
        return False
    try:
        probe = mint.explain("probe", copy.copy(panel))
    except ExplainError:
        return False
    try:
        labels = {" ".join(str(t).split()) for ax in probe.fig.axes for t in (ax.get_xlabel(), ax.get_ylabel()) if t}
    finally:
        probe.fig.clear()
    return " ".join(measure.split()) in labels


def _headerless(panel: Any, panel_titles: bool) -> Any:
    """A copy of ``panel`` whose header the figure will not draw (spec, data unchanged).

    mintfig's own kinds keep their label and unit (the measure line is often the only
    statement of the axis) unless an axis label already says the same."""
    from mintfig._explain.core import Panel

    if not isinstance(panel, Panel):
        return panel
    out = copy.copy(panel)
    out.issues = list(panel.issues)
    keep_measure = not str(panel.kind).startswith("matter.") and not _axis_carries_measure(panel)
    for name in _HEADER_FIELDS:
        if name == "title" and panel_titles:
            continue
        if name in ("label", "unit") and keep_measure:
            continue
        setattr(out, name, None)
    return out


def caption_for(
    exp: Any,
    spec: JournalSpec,
    *,
    legend_keys: LegendKeys | None = None,
    notes: Mapping[str, str] | None = None,
) -> str:
    """The drafted legend for ``exp``: takeaway, one entry per panel, then disclosures."""
    from mintfig.bundle import _draft_caption

    notes = dict(panel_legends(exp) if notes is None else notes)
    return _draft_caption(
        fig=exp.fig,
        spec=spec,
        takeaway=exp.takeaway,
        takeaway_subtitle=exp.subtitle,
        panel_notes=notes or None,
        explanation=exp,
        source=exp.source,
        note=exp.note,
        legend_keys=legend_keys,
    )


def _to_manuscript(
    exp: mint.Explanation,
    spec: JournalSpec,
    width: str | float,
    *,
    legend_keys: LegendKeys | None = None,
    originals: Mapping[int, Any] | None = None,
) -> Manuscript:
    from mintfig.bundle import (
        _clamp_publication_fonts,
        _fit_horizontal_overflow,
        _strip_chat_chrome_and_refit,
    )

    fig = exp.fig
    width_mm = float(spec.resolve_width_mm(width))
    # The headline's top flag is a figure patch the strip below does not remove.
    for patch in [p for p in fig.patches if getattr(p, "_mintfig_top_flag", False)]:
        patch.set_visible(False)
    slide = slide_target(spec) is not None
    before = _axes_heights_mm(fig) if slide else {}
    with exp.theme.rc_context(spec):
        _strip_chat_chrome_and_refit(fig, spec, width_mm=width_mm, explanation=exp)
        _clamp_publication_fonts(fig, spec)
        _fit_horizontal_overflow(fig)
    # mintfig's strip paints panel tags black, which vanish on a dark ground (style="obsidian").
    from ._core import _is_dark

    if _is_dark(exp.theme):
        for txt in fig.texts:
            if getattr(txt, "_mintfig_panel_key", None) is not None:
                txt.set_color(exp.theme.ink)
    if slide:
        # The strip caps the height at the limit by squeezing the axes; the slide gate needs the
        # height the content wanted, so record it (the squeeze undone).
        after = _axes_heights_mm(fig)
        ratios = [after[k] / h for k, h in before.items() if k in after and h > 0]
        squeeze = min(ratios, default=1.0)
        height = float(fig.get_figheight()) * 25.4
        pad = 3.0  # mintfig's strip pads the content 3 mm top and bottom
        fig._mintmatter_natural_height_mm = (  # type: ignore[attr-defined]
            pad * 2 + (height - pad * 2) / squeeze if squeeze < 0.995 else height
        )
    # The figure is drawn without panel headers; the explanation's panels get them back,
    # so its legend, summary and spec describe the panels as built.
    for panel in exp.panels.values():
        source_panel = (originals or {}).get(id(panel))
        if source_panel is not None:
            for name in _HEADER_FIELDS:
                setattr(panel, name, getattr(source_panel, name))
    caption = caption_for(exp, spec, legend_keys=legend_keys)
    fig._mintfig_caption = caption  # type: ignore[attr-defined]
    return Manuscript(exp, spec, caption)


def _axes_heights_mm(fig: Any) -> dict[int, float]:
    h_mm = float(fig.get_figheight()) * 25.4
    return {id(ax): float(ax.get_position().height) * h_mm for ax in fig.axes if ax.get_visible()}


_PATHLIKE = re.compile(r"[/\\_]|\.[A-Za-z][A-Za-z0-9]{0,4}$")


def _source_text(text: str | None) -> str | None:
    """The source line typeset token by token: formulae as Unicode ("FeN4 model" -> FeN₄),
    file names and paths (a slash, an underscore, or an extension: NaCl_CuKa.xy) as written."""
    if not isinstance(text, str) or not text:
        return text
    out = []
    for tok in re.split(r"(\s+)", text):
        core = tok.strip("()[]{},;:'\"")
        out.append(tok if tok.isspace() or _PATHLIKE.search(core) else chem(tok, "unicode"))
    return "".join(out)


def _uni(text: str | None) -> str | None:
    return chem(text, "unicode") if isinstance(text, str) and text else text


def render(
    takeaway: str,
    *panels: Any,
    journal: str | JournalSpec | None = None,
    columns: str | float = "double",
    mode: Literal["explain", "manuscript"] = "explain",
    style: str | None = None,
    palette: str | None = None,
    width: str | float | None = None,
    kicker: str | None = None,
    subtitle: str | None = None,
    source: str | None = None,
    layout: Sequence[Sequence[str]] | None = None,
    density: str = "regular",
    strict_claims: bool = True,
    panel_titles: bool = False,
) -> mint.Explanation | Manuscript:
    """Render mintmatter (and mintfig) panels, at a journal's exact column width if named.

    ``journal="nature"`` (or ``"science"``, ``"acs"``/``"jacs"``, ``"wiley"``/``"adv_mater"``,
    ``"rsc"``, ``"aps"``/``"prb"``) builds the figure at that journal's ``columns`` width
    (``"single"``, ``"mid"``, ``"double"``, or millimetres; ``width=`` overrides it) in its
    type scale and panel-tag style. ``journal="slide_16x9"`` (``16:9``) or ``"slide_4x3"``
    (``4:3``) builds for a slide region (``columns="full"``, ``"two_thirds"``, ``"half"``,
    ``"third"``; see :mod:`mintmatter.slides`), and the result also has ``.title``,
    ``.notes`` and ``.size_px``. With no journal the figure is a screen figure and
    ``width`` is a mintfig preset (default ``"slide"``).

    ``mode="explain"`` keeps the headline, kicker and source line. ``mode="manuscript"``
    (needs ``journal=``) returns a :class:`Manuscript` on a white ground (``style=`` still
    wins): panel tags and content only; the takeaway, each panel's title and measure line
    move into the drafted legend, written the journal's way. ``panel_titles=True`` keeps
    the panel titles in a manuscript figure as well.

    The takeaway, kicker and subtitle are typeset with :func:`mintmatter.chem` (``LiCoO2``
    becomes LiCoO₂); in the source line only tokens that are not file names or paths are
    (``FeN4 model`` is typeset, ``NaCl_CuKa.xy`` and ``data/run1.csv`` are left as written). ``strict_claims`` (default ``True``) makes a takeaway
    number that contradicts a computed fact an error that blocks ``ship``; pass
    ``strict_claims=False`` for a warning.
    """
    if mode not in ("explain", "manuscript"):
        raise ExplainError(
            f"render(mode={mode!r}) is not a mode.",
            fix_hint='Use mode="explain" (headline, for chat and slides) or "manuscript" (journal figure).',
            rule="bad_mode",
        )
    profile = get_journal(journal) if journal is not None else None
    if mode == "manuscript" and profile is None:
        raise ExplainError(
            'render(mode="manuscript") needs journal=.',
            fix_hint='Pass journal="nature" (or science, acs, wiley, rsc, aps).',
            rule="bad_mode",
        )
    if mode == "manuscript":
        default_style = MANUSCRIPT_STYLE
    else:
        default_style = profile.default_style if profile else "folio"
    kwargs: dict[str, Any] = {
        "style": style or default_style,
        "kicker": _uni(kicker),
        "subtitle": _uni(subtitle),
        "source": _source_text(source),
        "density": density,
        "strict_claims": bool(strict_claims),
    }
    if profile is not None:
        spec = profile.spec
        slide = slide_target(spec)
        # An explain figure on a slide carries its headline, the slide's title: it is laid out
        # to the page height. A manuscript figure sits under the slide's title band.
        kwargs["target"] = slide.headline_spec if slide is not None and mode == "explain" else spec
        kwargs["width"] = width if width is not None else columns
    else:
        spec = None
        kwargs["width"] = width if width is not None else "slide"
    if palette is not None:
        kwargs["palette"] = palette
    if layout is not None:
        kwargs["layout"] = layout

    originals: dict[int, Any] = {}
    if mode == "manuscript":
        built = []
        for panel in panels:
            bare = _headerless(panel, panel_titles)
            if bare is not panel:
                originals[id(bare)] = panel
            built.append(bare)
        panels = tuple(built)
    if mode == "manuscript":
        # The source moves into the legend: a footer is never drawn, so no wrapped line of
        # it can be left behind when the chat chrome is stripped.
        kwargs["source"] = None
    exp = mint.explain(_uni(takeaway), *panels, **kwargs)
    if mode == "manuscript":
        exp.source = source
    if spec is None:
        return exp
    exp._mintmatter_journal = profile  # type: ignore[attr-defined]
    exp._mintmatter_columns = kwargs["width"]  # type: ignore[attr-defined]
    if mode == "manuscript":
        assert profile is not None
        out: Any = _to_manuscript(
            exp, spec, kwargs["width"], legend_keys=profile.legend_keys, originals=originals
        )
    else:
        _apply_tag_case(exp.fig, spec)
        out = exp
    if slide_target(spec) is not None:
        _slide_names(out, profile)
    return out


def _slide_names(obj: Any, profile: JournalProfile) -> None:
    """On a slide target the figure also answers ``.title`` (the takeaway, for the slide's
    title), ``.notes`` (the caption text, raw material for speaker notes) and ``.size_px``
    (its 1x pixel size, for placing it on the slide)."""
    from .slides import pixel_size

    exp = getattr(obj, "explanation", obj)
    obj.title = exp.takeaway
    obj.notes = getattr(obj, "caption", None) or caption_for(exp, exp.spec, legend_keys=profile.legend_keys)
    obj.size_px = pixel_size(obj)

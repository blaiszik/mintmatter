"""mintmatter: journal-grade materials and chemistry figures built on mintfig.

Every converted builder is a registered, data-carrying mintfig panel kind
(``matter.xrd`` ...): its spec round-trips through JSON (``mint.load``, ``mint.edit``),
its facts are computed from the data (:func:`facts`), and its text and line sizes follow
the target, so ``mm.render(..., journal="nature", columns="single")`` is an exact 89 mm
figure. Importing this package registers the kinds (mintfig also imports it on demand
through the ``mintfig.panels`` entry point).
"""

from __future__ import annotations

__version__ = "0.3.0"

from ._core import (
    Fact,
    MatterCtx,
    data,
    facts,
    kind_arguments,
    matter_kind,
    matter_kinds,
    matter_panel,
    rebuild,
)
from ._geometry import (
    Bonds,
    Polyhedron,
    View,
    best_view,
    complete_boundary,
    find_polyhedra,
    guess_bonds,
    nearest_zone_axis,
    reduced_formula,
    supercell,
    zone_axis_view,
)
from ._text import chem, parse_space_group, space_group
from .advanced import arrhenius, ashby, chem_space, operando_contour
from .agent import auto, edit, figure, inspect, load_spec
from .animate import (
    ANIMATION_FORMATS,
    AnimationResult,
    animate_structure,
    measure_animation_flicker,
    save_animation,
)
from .astro import ASTRO_LINES_ANGSTROM, astro_spectrum, cutout, hr_diagram, light_curve, sky_map
from .audit import check_chem, check_matter
from .battery import cycling, dqdv, gcd, rate_capability
from .brillouin import brillouin_zone
from .catalysis import reaction_profile, volcano
from .chem_pot import chem_pot
from .crystallography import Reflection, bragg_positions
from .cumulative import cumulative_error
from .diffraction import xrd
from .dynamics import msd, phonon, rdf
from .eds import eds_map, line_profile
from .electrochem import cv, nyquist
from .electronic import band_dos
from .fix import fix
from .iconic import FRAUNHOFER_NM, nuclides, specimens, spectrum_strip
from .insitu import pattern_stack
from .io import (
    AstroImage,
    Echem,
    Image,
    Impedance,
    Pattern,
    SpaceGroup,
    Spectrum,
    Structure,
    read,
    read_fits,
    write_fits_image,
)
from .journals import (
    JOURNAL_ALIASES,
    MANUSCRIPT_STYLE,
    MATTER_JOURNALS,
    JournalProfile,
    Manuscript,
    caption_for,
    get_journal,
    panel_legend,
    panel_legends,
    render,
)
from .kinetics import lsv, tafel
from .microscopy import micrograph
from .ml import learning_curve, parity_density
from .mlip import parity
from .periodic import periodic_table
from .phase import phase_diagram, pourbaix
from .physics import arpes, bloch, corner, hist_ratio, hysteresis
from .review import review, review_brief, review_sheet, review_text
from .rules import rule_table
from .schema import schema
from .slides import SLIDE_TARGETS, slide_regions
from .spectroscopy import spectrum, xps
from .structures import (
    crystal,
    from_ase,
    from_pymatgen,
    molecule,
    molecule3d,
    validate_molecule_2d,
)
from .symmetry import spacegroup_bar
from .thermo import convex_hull, isotherm, ternary
from .xas import exafs, xanes

__all__ = [
    "ANIMATION_FORMATS",
    "ASTRO_LINES_ANGSTROM",
    "FRAUNHOFER_NM",
    "JOURNAL_ALIASES",
    "MANUSCRIPT_STYLE",
    "MATTER_JOURNALS",
    "SLIDE_TARGETS",
    "AnimationResult",
    "AstroImage",
    "Bonds",
    "Echem",
    "Fact",
    "Image",
    "Impedance",
    "JournalProfile",
    "Manuscript",
    "MatterCtx",
    "Pattern",
    "Polyhedron",
    "Reflection",
    "SpaceGroup",
    "Spectrum",
    "Structure",
    "View",
    "__version__",
    "animate_structure",
    "arpes",
    "arrhenius",
    "ashby",
    "astro_spectrum",
    "auto",
    "band_dos",
    "best_view",
    "bloch",
    "bragg_positions",
    "brillouin_zone",
    "caption_for",
    "check_chem",
    "check_matter",
    "chem",
    "chem_pot",
    "chem_space",
    "complete_boundary",
    "convex_hull",
    "corner",
    "crystal",
    "cumulative_error",
    "cutout",
    "cv",
    "cycling",
    "data",
    "dqdv",
    "edit",
    "eds_map",
    "exafs",
    "facts",
    "figure",
    "find_polyhedra",
    "fix",
    "from_ase",
    "from_pymatgen",
    "from_pymatviz",
    "gcd",
    "get_journal",
    "guess_bonds",
    "hist_ratio",
    "hr_diagram",
    "hysteresis",
    "inspect",
    "isotherm",
    "kind_arguments",
    "learning_curve",
    "light_curve",
    "line_profile",
    "load_spec",
    "lsv",
    "matter_kind",
    "matter_kinds",
    "matter_panel",
    "measure_animation_flicker",
    "micrograph",
    "molecule",
    "molecule3d",
    "msd",
    "nearest_zone_axis",
    "nuclides",
    "nyquist",
    "operando_contour",
    "panel_legend",
    "panel_legends",
    "parity",
    "parity_density",
    "parse_space_group",
    "pattern_stack",
    "periodic_table",
    "phase_diagram",
    "phonon",
    "pourbaix",
    "rate_capability",
    "rdf",
    "reaction_profile",
    "read",
    "read_fits",
    "rebuild",
    "reduced_formula",
    "render",
    "review",
    "review_brief",
    "review_sheet",
    "review_text",
    "rule_table",
    "save_animation",
    "schema",
    "sky_map",
    "slide_regions",
    "space_group",
    "spacegroup_bar",
    "specimens",
    "spectrum",
    "spectrum_strip",
    "supercell",
    "tafel",
    "ternary",
    "to_pymatviz",
    "to_pymatviz_payload",
    "validate_molecule_2d",
    "volcano",
    "write_fits_image",
    "xanes",
    "xps",
    "xrd",
    "zone_axis_view",
]


# The demonstration builders moved to mintmatter.examples. They stay reachable as
# mm.build_* (the gallery uses them) but are not part of the public API.
_EXAMPLES = frozenset(
    {
        "build_aspirin_esp_2d_data",
        "build_c60_fullerene",
        "build_caffeine_3d",
        "build_dual_atom_ni_fe_n6_data",
        "build_gc_basepair_3d",
        "build_layered_licoo2",
        "build_mof5_cage",
        "build_oseltamivir_2d_data",
        "build_perovskite_supercell",
        "build_rubpy3_3d",
        "build_twisted_bilayer_graphene",
        "octahedron_faces",
    }
)


_LAZY_PYMATVIZ = frozenset({"from_pymatviz", "to_pymatviz", "to_pymatviz_payload"})


def __getattr__(name: str):  # module-level lazy attribute (PEP 562)
    if name in _LAZY_PYMATVIZ:
        from . import pymatviz

        return getattr(pymatviz, name)
    if name in _EXAMPLES:
        from . import examples

        return getattr(examples, name)
    raise AttributeError(f"module 'mintmatter' has no attribute {name!r}")

"""The prototype's 17 showcase plates, rebuilt so each is true at the width it names.

The prototype (``prototypes/mintmatter/showcase.py``, frozen) drew every plate 240 mm wide
while its header printed a journal width such as "(183 MM)", typed its headline numbers,
and carried several panel mistakes. Here each plate is built with ``mm.render(...,
journal=, columns=)`` at the journal's exact column width (resolved by preset name), in
explain mode and in manuscript mode; every number in a headline or title is formatted in
from the panels' computed facts; and every plate is audited with ``mm.check_matter``.

The plates live in the ``showcase/`` package beside this file, one module per plate
(``showcase/pNN_*.py``). Outputs go to ``output/showcase/``: ``NN_<name>.png``,
``NN_<name>_manuscript.png``, ``NN_<name>.json`` per plate, plate 09's four-journal
sheet, and ``before_after.png`` pairing each original with its rebuild at true scale.

    .venv/bin/python gallery/showcase.py              # everything
    .venv/bin/python gallery/showcase.py --plate 01   # one plate
    .venv/bin/python gallery/showcase.py --sheets     # sheets only
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the showcase/ package beside this file (a package wins over this module)

import showcase


def _line(rec: dict) -> str:
    sizes = "  ".join(f"{m} {w:.1f}×{h:.1f}" for m, (w, h) in rec["sizes_mm"].items())
    ship = " ".join(f"{m}={rec['ship'][m]}" for m in rec["ship"])
    blocking = sorted({i["rule"] for rows in rec["blocking"].values() for i in rows})
    return f"{rec['plate']:>4} {rec['name']:<28} {ship:<34} mm: {sizes}" + (f"  BLOCKING {blocking}" if blocking else "")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plate", nargs="*", help="plate numbers to build (default: all)")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--sheets", action="store_true", help="only redraw the before/after sheet from existing files")
    args = ap.parse_args(argv)
    out = showcase.OUT
    out.mkdir(parents=True, exist_ok=True)
    ok = True
    if not args.sheets:
        for plate in showcase.select(args.plate):
            t0 = time.time()
            rec = showcase.build(plate, out, dpi=args.dpi)
            ok &= all(rec["ship"].values())
            print(_line(rec), f"({time.time() - t0:.0f} s)", flush=True)
        if not args.plate or "09" in args.plate or "9" in args.plate:
            from showcase import p09_journals

            rec = p09_journals.build(out, dpi=args.dpi)
            ok &= all(all(v.values()) for v in rec["ship"].values())
            print(p09_journals.summary_line(rec), flush=True)
    if not args.plate:
        from showcase import sheets

        path = sheets.before_after(out)
        print(path)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

"""Snapshots behind plates R and S: OMol25, OPoly26, the solar spectrum and the nuclides.

Figures read only the small files beside this script. ``MANIFEST.json`` records where each
came from, its licence, the credit to print and what was done to it. The two FAIR datasets
are read from ColabFit's open copies: OMol25 through the Hugging Face rows service, OPoly26
by streaming a few parquet columns (this step needs ``pyarrow``). From the repository root::

    python gallery/data/iconic/fetch.py                  # everything
    python gallery/data/iconic/fetch.py nuclides.csv     # one snapshot
    python gallery/data/iconic/fetch.py --raw /tmp/raw   # keep and reuse the raw downloads
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
OMOL_ROWS = (
    "https://datasets-server.huggingface.co/rows?dataset=colabfit%2FOMol25_train_4M&config=default"
    "&split=train&offset={offset}&length=100"
)
#: 56 evenly spaced pages of 100 rows; the dataset itself is stored in random order.
OMOL_OFFSETS = tuple(5000 + 16500 * k for k in range(56))
OPOLY = "https://huggingface.co/datasets/colabfit/OPoly26-val/resolve/main/co/co_0.parquet"
OPOLY_ROWS = 12000
HSRS = "https://lasp.colorado.edu/lisird/latis/dap/tsis1_hsrs_p025nm.csv?wavelength,irradiance&wavelength>=390&wavelength<=700"
NUBASE = "https://www-nds.iaea.org/amdc/ame2020/nubase_4.mas20.txt"

#: OMol25 metal complexes drawn in plate R: one metal in the middle of a connected cage.
METALS = (
    "C11H21F3IMnO4P2", "C21H37AsBCuN6", "C13H25F2MoO6", "C20H34N10PPdSb", "C18H25N2O8S4W", "C27H26Cl2NReS",
    "C12H24IrNO9", "C17H14AuClN4O", "C21H18N4OZr", "C30H55N4OOsP2S", "C20H28ClN3O4Ru", "C22H33GeN2ORh",
)  # fmt: skip
#: OPoly26 rows (0-based, in file order) drawn in plate R.
CLUSTERS = (333, 765, 1465, 1583, 3635, 5461, 6748, 7718, 8106, 11648)
#: Ions whose surroundings are counted, and how far their first shell reaches (Å).
SHELL = {"Na": 3.0, "Ca": 3.0, "K": 3.3}
UNITS = {
    "ys": 1e-24, "zs": 1e-21, "as": 1e-18, "ps": 1e-12, "ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0, "m": 60.0,
    "h": 3600.0, "d": 86400.0, "y": 31557600.0, "ky": 3.15576e10, "My": 3.15576e13, "Gy": 3.15576e16,
    "Ty": 3.15576e19, "Py": 3.15576e22, "Ey": 3.15576e25, "Zy": 3.15576e28, "Yy": 3.15576e31,
}  # fmt: skip


def _open(url: str, **headers: str) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": "mintmatter-gallery-fetch", **headers})
    return urllib.request.urlopen(request, timeout=180)  # fixed https URLs


def _csv(header: list[str], rows: list[list[Any]]) -> bytes:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return out.getvalue().encode()


def _symbols(numbers: list[int]) -> list[str]:
    from mintmatter.structures import ELEMENT_Z

    names = {z: s for s, z in ELEMENT_Z.items()}
    return [names[z] for z in numbers]


def _molecule(entry: dict[str, Any], **more: Any) -> dict[str, Any]:
    return {"id": entry["configuration_id"], "formula": entry["chemical_formula_hill"], **more,
            "symbols": _symbols(entry["atomic_numbers"]), "coords": [[round(v, 3) for v in p] for p in entry["positions"]]}  # fmt: skip


# --------------------------------------------------------------------------- raw downloads


def raw_omol(raw_dir: Path | None) -> bytes:
    pages = []
    for offset in OMOL_OFFSETS:
        kept = raw_dir / f"r{offset}.json" if raw_dir else None
        if kept and kept.exists():
            page = json.loads(kept.read_bytes())
        else:
            page = json.loads(_open(OMOL_ROWS.format(offset=offset)).read())
            time.sleep(1.5)  # the public endpoint limits the request rate
            if kept:
                kept.write_text(json.dumps(page))
        pages.append([item["row"] for item in page["rows"]])
    return json.dumps([row for page in pages for row in page]).encode()


class _Remote(io.RawIOBase):
    """A web file that answers reads with range requests, so parquet loads only what it needs."""

    def __init__(self, url: str) -> None:
        with _open(url, Range="bytes=0-0") as first:
            self.url, self.size = first.url, int(first.headers["Content-Range"].rpartition("/")[2])
        self.at = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, offset: int, whence: int = 0) -> int:
        self.at = {0: offset, 1: self.at + offset, 2: self.size + offset}[whence]
        return self.at

    def read(self, count: int = -1) -> bytes:
        count = self.size - self.at if count < 0 else min(count, self.size - self.at)
        if count <= 0:
            return b""
        with _open(self.url, Range=f"bytes={self.at}-{self.at + count - 1}") as part:
            data = part.read()
        self.at += len(data)
        return data


def raw_opoly(raw_dir: Path | None) -> bytes:
    kept = raw_dir / "poly.json" if raw_dir else None
    if kept and kept.exists():
        return kept.read_bytes()
    import pyarrow.parquet as pq

    file = pq.ParquetFile(_Remote(OPOLY), buffer_size=4 << 20, pre_buffer=False)
    rows: list[dict[str, Any]] = []
    for batch in file.iter_batches(
        batch_size=500, columns=["chemical_formula_hill", "nsites", "atomic_numbers", "positions", "configuration_id"]
    ):
        rows += batch.to_pylist()
        if len(rows) >= OPOLY_ROWS:
            break
    data = json.dumps(rows[:OPOLY_ROWS]).encode()
    if kept:
        kept.write_bytes(data)
    return data


def _plain(url: str, stem: str) -> Any:
    def load(raw_dir: Path | None) -> bytes:
        kept = raw_dir / stem if raw_dir else None
        if kept and kept.exists():
            return kept.read_bytes()
        data = _open(url).read()
        if kept:
            kept.write_bytes(data)
        return data

    return load


# --------------------------------------------------------------------------- snapshots


def omol_metals(raw: bytes) -> bytes:
    rows = {r["chemical_formula_hill"]: r for r in json.loads(raw) if '"metal_complexes"' in r["property_metadata"]}
    picked = [
        _molecule(rows[f], charge=json.loads(rows[f]["property_metadata"])["charge"]) for f in METALS
    ]
    return json.dumps(picked, separators=(",", ":")).encode()


def omol_elements(raw: bytes) -> bytes:
    rows = json.loads(raw)
    count = Counter(s for r in rows for s in set(_symbols(r["atomic_numbers"])))
    return _csv(["element", "molecules", "sampled"], [[s, n, len(rows)] for s, n in count.most_common()])


def opoly_clusters(raw: bytes) -> bytes:
    rows = json.loads(raw)
    return json.dumps([_molecule(rows[k], row=k) for k in CLUSTERS], separators=(",", ":")).encode()


def opoly_ions(raw: bytes) -> bytes:
    """Heavy atoms in the first shell of every Na, K and Ca ion."""
    out = []
    for k, row in enumerate(json.loads(raw)):
        if not {11, 19, 20} & set(row["atomic_numbers"]):
            continue
        symbols, points = _symbols(row["atomic_numbers"]), row["positions"]
        for i, ion in enumerate(symbols):
            if ion not in SHELL:
                continue
            around = sorted((math.dist(points[i], p), s) for j, (p, s) in enumerate(zip(points, symbols)) if j != i and s != "H")
            shell = [s for d, s in around if d < SHELL[ion]]
            out.append([k, i, ion, around[0][1], f"{around[0][0]:.2f}", shell.count("O"), len(shell) - shell.count("O")])
    return _csv(["row", "atom", "ion", "nearest", "distance_angstrom", "oxygens", "others"], out)


def sun(raw: bytes) -> bytes:
    """Every other sample (0.01 nm apart), in the units of the original."""
    rows = list(csv.reader(io.StringIO(raw.decode())))[1:]
    return _csv(["wavelength_nm", "irradiance"], [[f"{float(a):.3f}", f"{float(b):.4g}"] for a, b in rows[::2]])


def nuclides(raw: bytes) -> bytes:
    """Ground states with an adopted entry; NUBASE's fixed columns are described in its header."""
    out = []
    for line in raw.decode("latin-1").splitlines():
        if line.startswith("#") or line[7:8] != "0" or not line[114:118].strip():
            continue
        mass, z = int(line[:3]), int(line[4:7])
        value, unit = line[69:78].strip().rstrip("#").lstrip("<>~"), line[78:80].strip()
        known = unit in UNITS and re.fullmatch(r"[\d.eE+-]+", value)
        out.append([z, mass - z, int(value == "stbl"), f"{float(value) * UNITS[unit]:.6g}" if known else ""])
    return _csv(["protons", "neutrons", "stable", "half_life_s"], out)


OMOL = ("CC BY 4.0", "OMol25, Levine et al. 2025 (arXiv:2505.08762), via ColabFit")
POLY = ("CC BY 4.0", "OPoly26, Levine et al. 2025 (arXiv:2512.23117), via ColabFit")
JOBS: dict[str, tuple[str, Any, Any, tuple[str, str], str]] = {
    "omol25_metals.json": (OMOL_ROWS, raw_omol, omol_metals, OMOL, "12 metal complexes picked from 5,600 sampled molecules"),
    "omol25_elements.csv": (OMOL_ROWS, raw_omol, omol_elements, OMOL, "molecules holding each element, of 5,600 sampled"),
    "opoly26_clusters.json": (OPOLY, raw_opoly, opoly_clusters, POLY, "10 structures picked from the first 12,000 validation rows"),
    "opoly26_ions.csv": (OPOLY, raw_opoly, opoly_ions, POLY, "every Na, K and Ca ion in the first 12,000 validation rows"),
    "sun_visible.csv": (HSRS, _plain(HSRS, "hsrs.csv"), sun,
                        ("CC BY 4.0", "TSIS-1 HSRS, Coddington et al. 2021, doi:10.1029/2020GL091709"), "390 to 700 nm, every other sample"),
    "nuclides.csv": (NUBASE, _plain(NUBASE, "nubase"), nuclides,
                     ("CC BY 3.0", "NUBASE2020, Kondev et al. 2021, doi:10.1088/1674-1137/abddae"), "ground states; half-lives in seconds"),
}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help=f"snapshots to refresh (default: all): {', '.join(JOBS)}")
    parser.add_argument("--raw", type=Path, help="directory that keeps and reuses the raw downloads")
    args = parser.parse_args()
    path = HERE / "MANIFEST.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"files": {}}
    loaded: dict[Any, bytes] = {}
    for name in args.names or JOBS:
        url, load, transform, (licence, credit), note = JOBS[name]
        if load not in loaded:
            loaded[load] = load(args.raw)
        payload = transform(loaded[load])
        (HERE / name).write_bytes(payload)
        manifest["files"][name] = {
            "source_url": url, "upstream_sha256": hashlib.sha256(loaded[load]).hexdigest(),
            "snapshot_sha256": hashlib.sha256(payload).hexdigest(), "license": licence, "credit": credit,
            "transform": note, "retrieved_at": dt.date.today().isoformat(),
        }  # fmt: skip
        print(f"OK  {name}  {len(payload):>8,} bytes")
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

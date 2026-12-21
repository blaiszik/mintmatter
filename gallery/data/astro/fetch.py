"""Refresh the vendored real-data snapshots behind Plate N (astrophysics).

Network access happens only here. ``gallery/plate_n_astrophysics.py`` and the tests
read the snapshot files in this directory and never fetch anything. Every snapshot is
recorded in ``MANIFEST.json`` with its source URL, retrieval date, upstream and
snapshot SHA-256, licence, required acknowledgement and the transform applied.

Run from the ``mintmatter`` repository root (stdlib + NumPy)::

    python gallery/data/astro/fetch.py
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import ssl
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

DATA_DIR = Path(__file__).resolve().parent
UA = {"User-Agent": "mintmatter-gallery-fetch"}

GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
GAIA_LICENSE = "Gaia data are open and free to use, provided credit is given to 'ESA/Gaia/DPAC'"
GAIA_CREDIT = "ESA/Gaia/DPAC; Gaia Collaboration 2022, Gaia DR3, doi:10.5270/esa-qa4lep3"

#: M67 (NGC 2682): cone centre, mean proper motion and parallax window for a clean member list.
M67_QUERY = (
    "SELECT source_id, ra, dec, parallax, pmra, pmdec, phot_g_mean_mag, bp_rp "
    "FROM gaiadr3.gaia_source "
    "WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', 132.846, 11.814, 0.5)) "
    "AND parallax BETWEEN 1.0 AND 1.4 AND parallax_over_error > 10 "
    "AND SQRT(POWER(pmra + 10.97, 2) + POWER(pmdec + 2.94, 2)) < 0.8 "
    "AND phot_g_mean_mag < 18.5 AND bp_rp IS NOT NULL"
)
SKY_QUERY = "SELECT l, b FROM gaiadr3.gaia_source WHERE random_index < 25000"

TESS_URL = (
    "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:TESS/product/"
    "tess2018234235059-s0002-0000000100100827-0121-s_lc.fits"
)
TESS_LICENSE = "NASA/MAST public data, no copyright restrictions; acknowledgement requested"
TESS_CREDIT = (
    "TESS mission (NASA), SPOC 2-min light curve of WASP-18 (TIC 100100827), Sector 2, via MAST. "
    "Funding for the TESS mission is provided by the NASA Explorer Program."
)
#: Hours either side of mid-transit kept in the snapshot.
TESS_WINDOW_H = 3.6

PARSEC_URL = "https://stev.oapd.inaf.it/cgi-bin/cmd_3.7"
PARSEC_FORM = {
    "cmd_version": "3.7", "track_parsec": "parsec_CAF09_v1.2S", "track_colibri": "parsec_CAF09_v1.2S_S_LMC_08_web",
    "track_postagb": "no", "n_inTPC": "10", "eta_reimers": "0.2", "kind_interp": "1", "kind_postagb": "-1",
    "photsys_file": "YBC_tab_mag_odfnew/tab_mag_gaiaEDR3.dat", "photsys_version": "YBCnewVega",
    "dust_sourceM": "dpmod60alox40", "dust_sourceC": "AMCSIC15", "kind_mag": "2", "kind_dust": "0",
    "extinction_av": "0.0", "extinction_coeff": "constant", "extinction_curve": "cardelli", "kind_LPV": "1",
    "imf_file": "tab_imf/imf_kroupa_orig.dat", "isoc_isagelog": "1", "isoc_lagelow": "9.4",
    "isoc_lageupp": "9.8", "isoc_dlage": "0.2", "isoc_ismetlog": "0", "isoc_zlow": "0.0152",
    "isoc_zupp": "0.0152", "isoc_dz": "0.0", "output_kind": "0", "output_evstage": "1",
    "lf_maginf": "-15", "lf_magsup": "20", "lf_deltamag": "0.5", "sim_mtot": "1.0e4", "submit_form": "Submit",
}
PARSEC_LICENSE = "No formal licence stated; free for scientific use with citation (CMD web service terms)"
PARSEC_CREDIT = "PARSEC v1.2S isochrones via CMD 3.7 (Bressan et al. 2012, MNRAS 427, 127; Chen et al. 2019 YBC)"


#: Literature parameters used to place M67 on the absolute colour-magnitude plane. Not fetched;
#: written next to the snapshots so the figure module carries no hand-typed numbers.
M67_PARAMETERS = {
    "ebv": 0.041,
    "ebv_source": "Taylor 2007, AJ 133, 370 (M67 reddening)",
    "r_g": 2.740,
    "r_bp_rp": 1.339,
    "extinction_source": "Casagrande & VandenBerg 2018, MNRAS 479, L102 (Gaia A_G and E(BP-RP) per E(B-V))",
    "isochrone_z": 0.0152,
    "isochrone_z_note": "solar metallicity; M67 [Fe/H] is close to solar",
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _get(url: str, form: dict[str, str] | None = None) -> bytes:
    body = urllib.parse.urlencode(form).encode() if form is not None else None
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=body, headers=UA), timeout=180) as resp:  # noqa: S310
            return resp.read()
    except urllib.error.URLError as err:
        if not isinstance(err.reason, ssl.SSLCertVerificationError):
            raise
        # Some hosts (stev.oapd.inaf.it) serve an incomplete certificate chain that the
        # system curl resolves; fall back to it, still with certificate verification on.
        cmd = ["curl", "-sS", "--fail", "--max-time", "180", "-A", UA["User-Agent"], url]
        if body is not None:
            cmd[1:1] = ["--data-binary", "@-"]
        return subprocess.run(cmd, input=body, capture_output=True, check=True).stdout  # noqa: S603


def _gaia(query: str, attempts: int = 4) -> bytes:
    """Run one ADQL query on the Gaia archive sync endpoint, retrying its transient 503s."""
    form = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}
    for k in range(attempts):
        try:
            raw = _get(GAIA_TAP, form)
            if not raw.lstrip().startswith(b"<"):
                return raw
        except urllib.error.HTTPError as err:
            if err.code != 503:
                raise
        time.sleep(20.0 * (k + 1))
    raise RuntimeError("Gaia TAP kept returning errors; retry later.")


# --- minimal FITS binary-table reader (TESS light curves; no astropy needed) ---------------
_TFORM = {"D": ">f8", "E": ">f4", "J": ">i4", "I": ">i2", "K": ">i8", "B": "u1", "L": "S1", "A": "S1"}


def _header(buf: bytes, start: int) -> tuple[dict[str, str], int]:
    cards: dict[str, str] = {}
    pos = start
    while True:
        block = buf[pos : pos + 2880]
        pos += 2880
        for i in range(0, 2880, 80):
            card = block[i : i + 80].decode("ascii", "replace")
            key = card[:8].strip()
            if key == "END":
                return cards, pos
            if card[8:10] == "= ":
                cards[key] = card[10:].split("/")[0].strip().strip("'").strip()


def _bintable(buf: bytes) -> tuple[dict[str, str], np.ndarray]:
    primary, pos = _header(buf, 0)
    hdr, pos = _header(buf, pos)
    if hdr.get("XTENSION") != "BINTABLE":
        raise RuntimeError("first extension is not a binary table")
    names, formats = [], []
    for k in range(1, int(hdr["TFIELDS"]) + 1):
        m = re.fullmatch(r"(\d*)([A-Z])", hdr[f"TFORM{k}"])
        rep, code = int(m.group(1) or 1), m.group(2)
        names.append(hdr[f"TTYPE{k}"])
        formats.append(f"{rep}{_TFORM[code]}" if code in "AL" or rep > 1 else _TFORM[code])
    dtype = np.dtype({"names": names, "formats": formats})
    if dtype.itemsize != int(hdr["NAXIS1"]):
        raise RuntimeError("row size does not match NAXIS1")
    rows = np.frombuffer(buf, dtype=dtype, count=int(hdr["NAXIS2"]), offset=pos)
    return {**primary, **hdr}, rows


def _box_ephemeris(t: np.ndarray, f: np.ndarray) -> tuple[float, float]:
    """Period and mid-transit time by a box search (90-min box, depth x sqrt(n) score) over 0.5–3 d."""
    best = (np.inf, 0.0, 0.0)
    for period in np.arange(0.5, 3.0, 0.0002):
        ph = ((t - t[0]) / period) % 1.0
        bins = np.minimum((ph * 400).astype(int), 399)
        sums = np.bincount(bins, f, 400)
        counts = np.bincount(bins, None, 400)
        width = max(int(round(400 * 0.0625 / period)), 1)
        ks = np.ones(width)
        s = np.convolve(np.concatenate([sums, sums[: width - 1]]), ks, "valid")
        c = np.convolve(np.concatenate([counts, counts[: width - 1]]), ks, "valid")
        snr = np.where(c > 5, (1.0 - s / np.maximum(c, 1)) * np.sqrt(c), -np.inf)
        j = int(np.argmax(snr))
        if -snr[j] < best[0]:
            best = (-snr[j], period, t[0] + (j + width / 2) / 400 * period)
    _, period, t0 = best
    # Refine on a fine grid around the coarse peak.
    for step in (0.00002, 0.000002):
        grid = np.arange(period - 20 * step, period + 20 * step, step)
        score = []
        for p in grid:
            ph = ((t - t0) / p + 0.5) % 1.0 - 0.5
            score.append(np.mean(f[np.abs(ph * p) < 0.02]))
        period = float(grid[int(np.argmin(score))])
    ph = ((t - t0) / period + 0.5) % 1.0 - 0.5
    near = np.abs(ph * period) < 0.04
    t0 = float(t0 + np.sum((ph * period)[near] * (1.0 - f[near])) / np.sum(1.0 - f[near]))
    return period, t0


def _tess_snapshot(raw: bytes) -> dict[str, Any]:
    hdr, rows = _bintable(raw)
    t = rows["TIME"].astype(float)
    f = rows["PDCSAP_FLUX"].astype(float)
    e = rows["PDCSAP_FLUX_ERR"].astype(float)
    ok = (rows["QUALITY"] == 0) & np.isfinite(t) & np.isfinite(f) & np.isfinite(e)
    t, f, e = t[ok], f[ok], e[ok]
    med = float(np.median(f))
    f, e = f / med, e / med
    period, t0 = _box_ephemeris(t, f)
    ph_h = (((t - t0) / period + 0.5) % 1.0 - 0.5) * period * 24.0
    keep = np.abs(ph_h) <= TESS_WINDOW_H
    return {
        "object": "WASP-18", "tic_id": int(hdr.get("TICID", "100100827")), "sector": int(hdr.get("SECTOR", "2")),
        "time_unit": "BTJD (BJD - 2457000)", "flux_note": "PDCSAP, normalised to the sector median",
        "ephemeris": {"period_d": round(period, 6), "t0_btjd": round(t0, 5),
                      "method": "box search over 0.5-3 d on the full quality-filtered sector"},
        "n_sector_points": int(ok.sum()),
        "time": np.round(t[keep], 6).tolist(),
        "flux": np.round(f[keep], 6).tolist(),
        "flux_err": np.round(e[keep], 6).tolist(),
    }


def _parsec_snapshot() -> tuple[bytes, bytes]:
    page = _get(PARSEC_URL, PARSEC_FORM).decode("utf-8", "replace")
    m = re.search(r"output\d+\.dat", page)
    if m is None:
        raise RuntimeError("CMD did not return an output file link.")
    raw = _get(f"https://stev.oapd.inaf.it/tmp/{m.group(0)}")
    lines = raw.decode().splitlines()
    head = next(ln for ln in lines if ln.startswith("# Zini")).lstrip("# ").split()
    col = {name: i for i, name in enumerate(head)}
    out = ["log_age,label,m_ini,G,BP,RP"]
    for ln in lines:
        if ln.startswith("#") or not ln.strip():
            continue
        v = ln.split()
        if int(v[col["label"]]) > 3:  # keep pre-MS, MS, subgiant and RGB (labels 0-3)
            continue
        out.append(",".join([v[col["logAge"]], v[col["label"]], v[col["Mini"]],
                             v[col["Gmag"]], v[col["G_BPmag"]], v[col["G_RPmag"]]]))
    return raw, ("\n".join(out) + "\n").encode()


def main() -> None:
    today = _dt.date.today().isoformat()
    files: dict[str, Any] = {}

    def record(name: str, payload: bytes, upstream: bytes, **meta: str) -> None:
        (DATA_DIR / name).write_bytes(payload)
        files[name] = {"upstream_sha256": _sha256(upstream), "snapshot_sha256": _sha256(payload), **meta}

    m67 = _gaia(M67_QUERY)
    record("m67_gaia_dr3.csv", m67, m67, source_url=GAIA_TAP, query=M67_QUERY, license=GAIA_LICENSE,
           credit=GAIA_CREDIT, transform="verbatim TAP CSV (cone 0.5 deg, parallax and proper-motion member cut)")

    sky_raw = _gaia(SKY_QUERY)
    lb = np.loadtxt(sky_raw.decode().splitlines()[1:], delimiter=",")
    sky = ("l,b\n" + "".join(f"{lv:.1f},{bv:.1f}\n" for lv, bv in lb)).encode()
    record("gaia_dr3_random_sky.csv", sky, sky_raw, source_url=GAIA_TAP, query=SKY_QUERY, license=GAIA_LICENSE,
           credit=GAIA_CREDIT, transform="Galactic l, b of the random_index < 25000 subset, rounded to 0.1 deg")

    tess_raw = _get(TESS_URL)
    tess = (json.dumps(_tess_snapshot(tess_raw), separators=(",", ":")) + "\n").encode()
    record("wasp18_tess_s2.json", tess, tess_raw, source_url=TESS_URL, license=TESS_LICENSE, credit=TESS_CREDIT,
           transform=(f"QUALITY == 0 cadences; PDCSAP flux / sector median; ephemeris from a box search; "
                      f"points within {TESS_WINDOW_H} h of mid-transit kept"))

    iso_raw, iso = _parsec_snapshot()
    record("parsec_isochrones_gaia.csv", iso, iso_raw, source_url=PARSEC_URL, license=PARSEC_LICENSE,
           credit=PARSEC_CREDIT, form=json.dumps(PARSEC_FORM, sort_keys=True),
           transform="solar metallicity Z = 0.0152, log age 9.4/9.6/9.8; labels 0-3; Gaia EDR3 G, BP, RP")

    params = (json.dumps(M67_PARAMETERS, indent=2, sort_keys=True) + "\n").encode()
    record("m67_parameters.json", params, params, source_url="literature (see *_source fields)",
           license="facts from the cited papers", credit=M67_PARAMETERS["ebv_source"] + "; " + M67_PARAMETERS["extinction_source"],
           transform="hand-entered from the cited papers")

    manifest = {"retrieved_at": today, "files": files}
    (DATA_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for name, entry in files.items():
        print(f"OK  {name}  {(DATA_DIR / name).stat().st_size / 1024:.0f} KB  {entry['snapshot_sha256'][:12]}")


if __name__ == "__main__":
    main()

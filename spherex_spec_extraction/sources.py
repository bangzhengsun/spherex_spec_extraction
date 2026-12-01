"""Build the list of sources that are fitted together with the target.

Positions are sky offsets (east, north) in arcsec from the target. Priority of positions:
user-supplied catalogue > Gaia DR3 (proper motion applied) > CatWISE2020.
"""
import csv

import numpy as np

COLUMNS = ["name", "east_arcsec", "north_arcsec", "sep_arcsec", "pos_from", "mag"]


def _f(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return np.nan


def read_user_catalog(path):
    """Read a CSV with columns ra, dec in degrees (ra_deg/dec_deg also accepted) and an optional name column."""
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return []
    keys = {k.lower(): k for k in rows[0]}
    rk = next((keys[k] for k in ("ra", "ra_deg", "raj2000") if k in keys), None)
    dk = next((keys[k] for k in ("dec", "dec_deg", "dej2000", "decj2000") if k in keys), None)
    nk = next((keys[k] for k in ("name", "source_uid", "id", "source_id") if k in keys), None)
    if rk is None or dk is None:
        raise ValueError(f"{path}: need 'ra' and 'dec' columns (degrees); found {list(rows[0])}")
    return [dict(name=(r[nk] if nk else f"u{i + 1:03d}"), ra=float(r[rk]), dec=float(r[dk])) for i, r in enumerate(rows)]


def build_sources(ra, dec, gaia=(), catwise=(), user=(), rmax=143.0, gmax=21.2, w1max=18.6,
                  epoch=2025.9, user_match=3.5, merge=5.0, target_match=1.0):
    """Return the source list: target first, then user sources, then catalogue sources sorted by distance.

    rmax          keep catalogue sources within this distance of the target [arcsec]
    gmax, w1max   faint limits for Gaia G and CatWISE W1
    epoch         observation epoch used to propagate Gaia positions (reference epoch 2016.0)
    user_match    a catalogue source closer than this to the target or to a user source is the same object
    merge         catalogue sources closer than this to an already kept one are merged (unresolved by SPHEREx)
    """
    cd = np.cos(np.deg2rad(dec))
    off = lambda a, d: ((a - ra) * cd * 3600.0, (d - dec) * 3600.0)
    out = [dict(name="target", e=0.0, n=0.0, src="target", mag="")]
    for u in user:
        e, n = off(u["ra"], u["dec"])
        if np.hypot(e, n) < target_match:
            continue                                        # the user's entry for the target itself
        out.append(dict(name=str(u["name"]), e=e, n=n, src="user", mag=""))
    cand = []
    for g in gaia:
        G = _f(g.get("phot_g_mean_mag"))
        if not G < gmax:
            continue
        pmra, pmdec = _f(g.get("pmra")), _f(g.get("pmdec")); dt = epoch - 2016.0
        a = float(g["ra"]) + (0 if np.isnan(pmra) else pmra * dt / 3.6e6 / cd)
        d = float(g["dec"]) + (0 if np.isnan(pmdec) else pmdec * dt / 3.6e6)
        cand.append((*off(a, d), "gaia", G - 4.0, f"G={G:.2f}"))
    for c in catwise:
        w1 = _f(c.get("w1mpro"))
        if not w1 < w1max:
            continue
        cand.append((*off(float(c["ra"]), float(c["dec"])), "catwise", w1, f"W1={w1:.2f}"))
    rest = []
    for e, n, src, rank, mag in sorted(cand, key=lambda t: (t[2] != "gaia", t[3])):
        if np.hypot(e, n) > rmax:
            continue
        if any(np.hypot(e - o["e"], n - o["n"]) < user_match for o in out):
            continue
        if any(np.hypot(e - o["e"], n - o["n"]) < merge for o in rest):
            continue
        rest.append(dict(name="", e=e, n=n, src=src, mag=mag))
    rest.sort(key=lambda o: np.hypot(o["e"], o["n"]))
    for i, o in enumerate(rest, 1):
        o["name"] = f"c{i:03d}"
    return out + rest


def write_sources(sources, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for o in sources:
            w.writerow([o["name"], f"{o['e']:.3f}", f"{o['n']:.3f}", f"{np.hypot(o['e'], o['n']):.2f}", o["src"], o["mag"]])


def read_sources(path):
    return [dict(name=r["name"], e=float(r["east_arcsec"]), n=float(r["north_arcsec"]),
                 src=r.get("pos_from", ""), mag=r.get("mag", "")) for r in csv.DictReader(open(path))]

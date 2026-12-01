"""Queries to IRSA: which SPHEREx exposures cover a position, and which catalogue sources surround it."""
import csv
import io
import time

import requests

TAP_URL = "https://irsa.ipac.caltech.edu/TAP/sync"


def tap(query, maxrec=2000000, tries=4, timeout=600):
    """Run a synchronous ADQL query against IRSA TAP and return the rows as a list of dicts."""
    last = None
    for i in range(tries):
        try:
            r = requests.get(TAP_URL, params={"QUERY": query, "FORMAT": "csv", "MAXREC": maxrec}, timeout=timeout)
            text = r.text
            if text.lstrip().startswith("<?xml"):
                raise RuntimeError(text[text.find("QUERY_STATUS"):][:300])
            return list(csv.DictReader(io.StringIO(text)))
        except Exception as exc:                       # network hiccup or transient server fault
            last = exc
            time.sleep(3 * (i + 1))
    raise RuntimeError(f"IRSA TAP query failed: {last}")


def find_exposures(ra, dec):
    """All SPHEREx Level 2 science images whose footprint contains (ra, dec) [deg, ICRS].

    Returns rows with obs_publisher_did, energy_bandpassname, time_bounds_lower/upper,
    time_exposure, uri (path under the IRSA archive root) and contentlength (bytes).
    Every public collection is searched (data releases, quick releases, deep and all-sky).
    """
    q = ("SELECT p.obs_publisher_did, p.energy_bandpassname, p.time_bounds_lower, p.time_bounds_upper, "
         "p.time_exposure, a.uri, a.contentlength "
         "FROM spherex.plane p JOIN spherex.artifact a ON a.planeid = p.planeid "
         f"WHERE CONTAINS(POINT('ICRS',{ra:.7f},{dec:.7f}), p.poly) = 1 AND a.producttype = 'science'")
    rows = tap(q)
    return [r for r in rows if r["uri"].endswith(".fits") and "/level2/" in r["uri"]]


def query_catalogs(ra, dec, radius_deg=0.04):
    """Gaia DR3 and CatWISE2020 sources within radius_deg of (ra, dec). Returns {'gaia': rows, 'catwise': rows}."""
    cone = f"CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.7f},{dec:.7f},{radius_deg:.5f}))=1"
    gaia = tap("SELECT source_id, ra, dec, phot_g_mean_mag, phot_rp_mean_mag, parallax, pmra, pmdec "
               f"FROM gaia_dr3_source WHERE {cone}")
    catwise = tap("SELECT source_name, ra, dec, w1mpro, w1sigmpro, w2mpro, w2sigmpro "
                  f"FROM catwise_2020 WHERE {cone}")
    return {"gaia": gaia, "catwise": catwise}

"""Local pixel -> sky transform of every stamp, taken from the exposure's own TAN-SIP WCS."""
import csv
import glob
import multiprocessing as mp
import os

import numpy as np
from astropy.io import fits

from .stamps import sky_wcs

COLUMNS = ["file", "det", "wl", "j_east_x", "j_east_y", "j_north_x", "j_north_y", "resid_east", "resid_north"]


def _one(args):
    f, ra, dec = args
    z = np.load(f)
    hdr = str(z["header"])
    ih = fits.Header.fromstring(hdr[hdr.index("XTENSION"):], sep="\n")
    w = sky_wcs(ih)
    xs, ys = float(z["xsrc"]), float(z["ysrc"])
    r, d = w.all_pix2world([xs, xs + 1, xs], [ys, ys, ys + 1], 0)
    cd = np.cos(np.deg2rad(dec))
    xi = (r - ra) * cd * 3600.0
    eta = (d - dec) * 3600.0
    # J maps detector offsets (dx, dy) [pix] to sky offsets (east, north) [arcsec]
    J = [xi[1] - xi[0], xi[2] - xi[0], eta[1] - eta[0], eta[2] - eta[0]]
    det = int(os.path.basename(os.path.dirname(f))[1])
    return [os.path.basename(f)[:-4], det, f"{float(z['wl']):.5f}", *[f"{v:.6f}" for v in J], f"{xi[0]:.5f}", f"{eta[0]:.5f}"]


def compute_jacobians(outdir, ra, dec, nproc=8):
    """Write <outdir>/wcs_jacobian.csv with one row per stamp; returns the number of stamps."""
    files = sorted(f for f in glob.glob(os.path.join(outdir, "stamps", "D*", "*.npz")) if not f.endswith(".tmp.npz"))
    with mp.get_context("fork").Pool(nproc) as p:
        rows = sorted(p.imap_unordered(_one, [(f, ra, dec) for f in files], chunksize=64))
    with open(os.path.join(outdir, "wcs_jacobian.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        w.writerows(rows)
    return len(rows)


def read_jacobians(outdir):
    """{file: array([j_east_x, j_east_y, j_north_x, j_north_y, resid_east, resid_north])}"""
    return {r["file"]: np.array([float(r[k]) for k in COLUMNS[3:]])
            for r in csv.DictReader(open(os.path.join(outdir, "wcs_jacobian.csv")))}

"""Combine per-exposure fluxes into the 102 SPHEREx spectral channels."""
import csv
import os

import numpy as np

CHANNEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "spectral_channels.csv")
COLUMNS = ["det", "subchan", "wl_um", "wl_min_um", "wl_max_um", "wl_eff_um", "n_exp", "n_used", "flux_uJy", "err_uJy", "chi2nu"]


def load_channels():
    """The 102 spectral channels (6 detectors x 17) from the SPHEREx spectral_channels calibration product."""
    return [dict(det=int(c["DETECTOR"]), subchan=int(c["SUBCHAN"]), wl=float(c["WAVELENGTH"]),
                 wl_min=float(c["WL_MIN"]), wl_max=float(c["WL_MAX"])) for c in csv.DictReader(open(CHANNEL_FILE))]


def combine(f, e, nclip=4.0):
    """Inverse-variance weighted mean with iterative clipping.

    Returns (mean, error, chi2_nu, n_used, n_total). The error is the formal one inflated by
    sqrt(chi2_nu) whenever chi2_nu > 1. Clipping needs at least 5 values; with fewer, all are used
    (all-sky positions typically have only one to three exposures per channel).
    """
    ok = np.isfinite(f) & np.isfinite(e) & (e > 0)
    f, e = f[ok], e[ok]
    keep = np.ones(f.size, bool)
    for _ in range(10):
        if keep.sum() < 5:
            break
        w = 1 / e[keep] ** 2
        mu = (w * f[keep]).sum() / w.sum()
        s = max(1.0, np.sqrt((((f[keep] - mu) / e[keep]) ** 2).sum() / (keep.sum() - 1)))
        new = np.abs(f - mu) < nclip * s * e
        if (new == keep).all():
            break
        keep = new
    n = int(keep.sum())
    if n == 0:
        return np.nan, np.nan, np.nan, 0, int(f.size)
    w = 1 / e[keep] ** 2
    mu = (w * f[keep]).sum() / w.sum()
    if n == 1:                                               # a single exposure: nothing to compare it with
        return mu, np.sqrt(1 / w.sum()), np.nan, 1, int(f.size)
    chi2n = (((f[keep] - mu) / e[keep]) ** 2).sum() / (n - 1)
    return mu, np.sqrt(1 / w.sum()) * max(1.0, np.sqrt(chi2n)), chi2n, n, int(f.size)


def extract_spectrum(outdir, fit_file="fit.npz", name=None, out_file="spectrum.csv", chi2max=3.0, tfracmin=0.7):
    """Write the 102-channel spectrum [uJy] of source `name` (default: the fit centre). Returns the rows.

    An exposure goes to the channel of its detector whose central wavelength is closest to the
    wavelength at the source position. Exposures with a poor fit (chi2/dof > chi2max times the median
    of their detector, or times 1 if that median is below 1) or with less than `tfracmin` of the
    source PSF inside the fit region are dropped.
    """
    z = np.load(os.path.join(outdir, fit_file))
    names = list(z["names"])
    k = names.index(name) if name else int(z["icenter"])
    f, e = z["flux"][:, k], z["err"][:, k]
    red = z["chi2"] / np.maximum(z["ndof"], 1)
    # bright sources have chi2/dof > 1 everywhere (PSF model mismatch), so the cut is relative to
    # the typical value of the detector
    ref = np.ones(len(red))
    for d in range(1, 7):
        if (z["det"] == d).any():
            ref[z["det"] == d] = max(1.0, np.median(red[z["det"] == d]))
    good = (red < chi2max * ref) & (z["tfrac"] > tfracmin) & np.isfinite(f)
    ch = load_channels(); rows = []
    for d in range(1, 7):
        cd = [c for c in ch if c["det"] == d]
        cen = np.array([c["wl"] for c in cd])
        m = good & (z["det"] == d)
        idx = np.argmin(np.abs(z["wl"][m][:, None] - cen[None, :]), axis=1) if m.any() else np.array([], int)
        for q, c in enumerate(cd):
            s = idx == q
            mu, er, c2, n, ntot = combine(f[m][s], e[m][s]) if s.any() else (np.nan, np.nan, np.nan, 0, 0)
            rows.append(dict(det=d, subchan=c["subchan"], wl_um=c["wl"], wl_min_um=c["wl_min"], wl_max_um=c["wl_max"],
                             wl_eff_um=float(np.mean(z["wl"][m][s])) if s.any() else np.nan, n_exp=ntot, n_used=n,
                             flux_uJy=1e3 * mu, err_uJy=1e3 * er, chi2nu=c2))
    with open(os.path.join(outdir, out_file), "w", newline="") as fh:
        w = csv.DictWriter(fh, COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({kk: (f"{v:.4f}" if isinstance(v, float) else v) for kk, v in r.items()})
    return rows

"""Joint PSF fit of a target and its neighbours on SPHEREx stamps.

Every exposure is fitted on its own. Source positions are fixed (sky offsets from the stamp
target), and the fluxes of all sources plus a planar background are solved by weighted linear
least squares with the exposure's ePSF (5x oversampled, 33x33):

    data = IMAGE - ZODI        weights = 1 / VARIANCE        mask = any FLAGS bit except SOURCE

The fit region is a circle of radius `rfit` pixels around the `center` source.
"""
import glob
import multiprocessing as mp
import os

import numpy as np
from scipy.ndimage import map_coordinates

from .geometry import read_jacobians
from .sources import read_sources
from .stamps import interp_wavelength

SRC_BIT = 1 << 21                 # FLAGS bit "SOURCE": a known source, not a defect
ARCSEC2_SR = 2.3504430539e-11
_G = {}


def psf_image(epsf, sx, sy, shape):
    """Pixel-centre samples of a unit-flux point source at stamp position (sx, sy) [0-based pixels]."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype("f8")
    dx, dy = xx - sx, yy - sy
    p = 25.0 * map_coordinates(epsf, [16 + 5 * dy, 16 + 5 * dx], order=3, mode="constant", cval=0.0)
    p[(np.abs(dx) > 3.2) | (np.abs(dy) > 3.2)] = 0.0       # ePSF footprint is +-3.3 pixels
    return p


def _fit_one(f):
    srcs, jac, ic, rfit, rstack = _G["src"], _G["jac"], _G["ic"], _G["rfit"], _G["rstack"]
    base = os.path.basename(f)[:-4]
    if base not in jac:
        return None
    z = np.load(f)
    det = int(os.path.basename(os.path.dirname(f))[1])
    J = jac[base][:4].reshape(2, 2); res = jac[base][4:6]
    Ji = np.linalg.inv(J)
    xs, ys = float(z["xsrc"]), float(z["ysrc"])
    tx, ty = xs - int(z["x0"]), ys - int(z["y0"])            # stamp target in stamp coordinates
    im = (z["img"] - z["zodi"]).astype("f8"); var = z["var"].astype("f8"); fl = z["flags"]
    n = im.shape[0]; half = (n - 1) / 2
    yy, xx = np.mgrid[0:n, 0:n].astype("f8")
    good = ((fl & ~SRC_BIT) == 0) & (fl != -1) & np.isfinite(im) & np.isfinite(var) & (var > 0)
    dc = Ji @ (np.array(srcs[ic]) - res)                      # centre source, pixels from the stamp target
    cx, cy = tx + dc[0], ty + dc[1]
    if not (rfit - 1 <= cx <= 2 * half - rfit + 1 and rfit - 1 <= cy <= 2 * half - rfit + 1):
        return None                                           # fit region would leave the stamp
    rpix = np.hypot(xx - cx, yy - cy)
    fit = good & (rpix <= rfit)
    if fit.sum() < 60:
        return None
    epsf = z["epsf"].astype("f8")
    wlbw = interp_wavelength(z["wave_x"], z["wave_y"], z["wave_values"].astype("f8"), xs + dc[0], ys + dc[1])
    cols, used = [], []
    for k, (e, nn) in enumerate(srcs):
        d = Ji @ (np.array([e, nn]) - res)
        if np.hypot(d[0] - dc[0], d[1] - dc[1]) > rfit + 3.3:
            continue
        p = psf_image(epsf, tx + d[0], ty + d[1], im.shape)
        if p[fit].sum() < 0.02:                               # no leverage on this source in the fit region
            continue
        cols.append(p); used.append(k)
    if ic not in used:
        return None
    jc = used.index(ic)
    A = np.stack([c[fit] for c in cols] + [np.ones(fit.sum()), (xx - cx)[fit], (yy - cy)[fit]], axis=1)
    w = 1.0 / var[fit]
    Aw = A * np.sqrt(w)[:, None]; b = im[fit] * np.sqrt(w)
    try:
        C = np.linalg.inv(Aw.T @ Aw)
    except np.linalg.LinAlgError:
        return None
    x = C @ (Aw.T @ b)
    chi2 = float(((b - Aw @ x) ** 2).sum()); ndof = int(fit.sum() - A.shape[1])
    omega = abs(np.linalg.det(J)) * ARCSEC2_SR * 1e9          # MJy/sr * pix -> mJy
    K = len(srcs)
    flux = np.full(K, np.nan); err = np.full(K, np.nan)
    flux[used] = x[:len(used)] * omega; err[used] = np.sqrt(np.diag(C)[:len(used)]) * omega
    sd = np.sqrt(np.diag(C)); corr = np.full(K, np.nan); corr[used] = (C[jc] / (sd[jc] * sd))[:len(used)]
    out = dict(file=base, det=det, wl=float(wlbw[0]), bw=float(wlbw[1]), flux=flux, err=err, chi2=chi2, ndof=ndof,
               bg=float(x[-3]), npix=int(fit.sum()), corr=corr, tfrac=float(cols[jc][fit].sum()))
    if rstack:
        plane = x[-3] + x[-2] * (xx - cx) + x[-1] * (yy - cy)
        model = sum(xk * c for xk, c in zip(x[:len(used)], cols))
        sel = good & (rpix <= rstack)
        ddx, ddy = (xx - cx)[sel], (yy - cy)[sel]             # offsets from the centre source
        out["e"] = (J[0, 0] * ddx + J[0, 1] * ddy).astype("f4")
        out["n"] = (J[1, 0] * ddx + J[1, 1] * ddy).astype("f4")
        out["d"] = (im - plane)[sel].astype("f4")
        out["m"] = model[sel].astype("f4")
    return out


def median_grid(e, n, v, edges):
    """Median of samples v at sky offsets (e, n) on a grid; image columns run east (left) to west (right)."""
    nb = len(edges) - 1
    ix = np.digitize(-e, edges) - 1; iy = np.digitize(n, edges) - 1
    m = (ix >= 0) & (ix < nb) & (iy >= 0) & (iy < nb)
    cell = iy[m] * nb + ix[m]; v = v[m]
    o = np.argsort(cell, kind="stable"); cell = cell[o]; v = v[o]
    st = np.full(nb * nb, np.nan, "f4")
    b = np.flatnonzero(np.diff(cell)) + 1
    for s, t in zip(np.r_[0, b], np.r_[b, len(cell)]):
        st[cell[s]] = np.median(v[s:t])
    return st.reshape(nb, nb)


def run_fit(outdir, sources_file="sources.csv", center="target", rfit=9.0, rstack=14.0, cell=2.0, nproc=8, tag=""):
    """Fit all stamps in `outdir`. Writes fit{tag}.npz (and fitstack{tag}.npz when rstack > 0).

    Returns a dict with the number of fitted exposures and the median reduced chi-square per detector.
    """
    S = read_sources(os.path.join(outdir, sources_file))
    names = [s["name"] for s in S]
    if center not in names:
        raise ValueError(f"centre source '{center}' is not in {sources_file}")
    _G.update(src=[(s["e"], s["n"]) for s in S], jac=read_jacobians(outdir), ic=names.index(center), rfit=rfit, rstack=rstack)
    files = sorted(f for f in glob.glob(os.path.join(outdir, "stamps", "D*", "*.npz")) if not f.endswith(".tmp.npz"))
    with mp.get_context("fork").Pool(nproc) as p:            # fork: workers inherit _G
        res = [r for r in p.imap_unordered(_fit_one, files, chunksize=64) if r is not None]
    if not res:
        raise RuntimeError("no exposure could be fitted")
    res.sort(key=lambda r: r["file"])
    g = lambda k: np.array([r[k] for r in res])
    np.savez_compressed(os.path.join(outdir, f"fit{tag}.npz"), files=g("file"), det=g("det"), wl=g("wl"), bw=g("bw"),
                        flux=g("flux"), err=g("err"), corr=g("corr"), chi2=g("chi2"), ndof=g("ndof"), bg=g("bg"),
                        npix=g("npix"), tfrac=g("tfrac"), names=np.array(names),
                        east=np.array([s["e"] for s in S]), north=np.array([s["n"] for s in S]),
                        center=center, icenter=names.index(center))
    if rstack:
        nb = int(round(2 * rstack * 6.2 / cell)) + 1
        edges = (np.arange(nb + 1) - nb / 2) * cell
        out = {"edges": edges, "cell": cell}
        for d in range(1, 7):
            rr = [r for r in res if r["det"] == d]
            if not rr:
                continue
            e = np.concatenate([r["e"] for r in rr]); n = np.concatenate([r["n"] for r in rr])
            dd = np.concatenate([r["d"] for r in rr]); mm = np.concatenate([r["m"] for r in rr])
            out[f"data{d}"] = median_grid(e, n, dd, edges); out[f"model{d}"] = median_grid(e, n, mm, edges)
            out[f"resid{d}"] = median_grid(e, n, dd - mm, edges)
        np.savez_compressed(os.path.join(outdir, f"fitstack{tag}.npz"), **out)
    red = g("chi2") / np.maximum(g("ndof"), 1); dets = g("det")
    return dict(n_fitted=len(res), n_stamps=len(files),
                chi2nu={d: float(np.median(red[dets == d])) for d in range(1, 7) if (dets == d).any()})

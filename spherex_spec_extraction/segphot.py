"""Segmentation-map ("isophotal") photometry for bright, extended sources.

The joint PSF fit treats every source as a point. For a galaxy much larger than the PSF this
loses flux, so this module instead sums the light inside a region on the sky:

1. All stamps are stacked in sky orientation into a detection image.
2. The region is either the part of the deblended segment containing the target (needs
   `photutils`) that is brighter than a fraction `level` of the target's peak surface
   brightness, or an ellipse given by the user. Detection of all sources (used to mask them
   from the sky) and the outline of the target are controlled separately: `threshold` (in sigma
   of the stack) for the former, `level` for the latter.
3. Optionally the point sources fitted by the joint PSF fit that lie outside the region are
   subtracted from every exposure, so that their wings are not counted.
4. In every exposure, each stamp pixel is weighted by the fraction of it that lies inside the
   region, and the sky is the clipped median of pixels that touch no segment:

       flux = sum_w (IMAGE - ZODI - neighbours - sky) * pixel_solid_angle * c

   c >= 1 corrects for flagged pixels inside the region using the stacked image as a template
   (exposures with c > `cmax` are dropped).

The result is the total light inside the region. It is not aperture-corrected, and sources
inside the region are not separated.
"""
import glob
import multiprocessing as mp
import os

import numpy as np

from .geometry import read_jacobians
from .psffit import ARCSEC2_SR, SRC_BIT, median_grid, psf_image

PIX = 6.15
SUB = (np.arange(5) + 0.5) / 5 - 0.5
_G = {}


# ------------------------------------------------------------------------------------------ stack
def _stack_one(f):
    jac = _G["jac"]
    base = os.path.basename(f)[:-4]
    if base not in jac:
        return None
    z = np.load(f)
    J = jac[base][:4].reshape(2, 2); res = jac[base][4:6]
    im = (z["img"] - z["zodi"]).astype("f8"); fl = z["flags"]
    n = im.shape[0]; half = (n - 1) / 2
    yy, xx = np.mgrid[0:n, 0:n].astype("f8")
    tx, ty = float(z["xsrc"]) - int(z["x0"]), float(z["ysrc"]) - int(z["y0"])
    good = ((fl & ~SRC_BIT) == 0) & (fl != -1) & np.isfinite(im)
    r = np.hypot(xx - tx, yy - ty)
    bgpix = im[good & ((fl & SRC_BIT) == 0) & (r > 0.6 * half)]
    if bgpix.size < 30:
        return None
    bg = np.median(bgpix)
    dx, dy = (xx - tx)[good], (yy - ty)[good]
    return ((J[0, 0] * dx + J[0, 1] * dy + res[0]).astype("f4"), (J[1, 0] * dx + J[1, 1] * dy + res[1]).astype("f4"),
            (im[good] - bg).astype("f4"))


def build_stack(outdir, cell=None, nproc=8):
    """Sky-aligned median stack per detector. Returns dict(edges, cell, D1..D6, detection, sigma)."""
    from astropy.stats import sigma_clipped_stats
    _G["jac"] = read_jacobians(outdir)
    files = {d: sorted(f for f in glob.glob(os.path.join(outdir, "stamps", f"D{d}", "*.npz")) if not f.endswith(".tmp.npz"))
             for d in range(1, 7)}
    nmax = max(len(v) for v in files.values())
    if nmax == 0:
        raise RuntimeError("no stamps found")
    half = (np.load(next(v for v in files.values() if v)[0])["img"].shape[0] - 1) // 2
    if cell is None:                                         # aim for about 20 samples per cell
        cell = float(np.clip(PIX * np.sqrt(20.0 / nmax), 2.0, PIX))
    ext = half * PIX
    nb = int(round(2 * ext / cell)) | 1
    edges = (np.arange(nb + 1) - nb / 2) * cell
    out = {"edges": edges, "cell": cell}
    for d, fl in files.items():
        if not fl:
            continue
        with mp.get_context("fork").Pool(nproc) as p:
            res = [r for r in p.imap_unordered(_stack_one, fl, chunksize=64) if r is not None]
        if res:
            out[f"D{d}"] = median_grid(np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res]),
                                       np.concatenate([r[2] for r in res]), edges)
    use = [d for d in (1, 2, 3, 4) if f"D{d}" in out] or [d for d in range(1, 7) if f"D{d}" in out]
    num = np.zeros((nb, nb)); den = np.zeros((nb, nb))
    for d in use:
        s = out[f"D{d}"]; ok = np.isfinite(s)
        sd = sigma_clipped_stats(s[ok], sigma=2.5, maxiters=10)[2] or 1.0
        num[ok] += s[ok] / sd ** 2; den[ok] += 1 / sd ** 2
    det = np.where(den > 0, num / np.maximum(den, 1e-30), np.nan)
    _, med, sd = sigma_clipped_stats(det[np.isfinite(det)], sigma=2.5, maxiters=20)
    out["detection"] = (det - med).astype("f4"); out["sigma"] = float(sd)
    return out


# ------------------------------------------------------------------------------------ segmentation
def ellipse_mask(edges, a, b, pa_deg):
    """Cells inside an ellipse centred on the target; a, b semi-axes [arcsec], PA of the major axis east of north."""
    c = (edges[:-1] + edges[1:]) / 2
    west, north = np.meshgrid(c, c)
    east = -west; pa = np.deg2rad(pa_deg)
    u = east * np.sin(pa) + north * np.cos(pa)
    v = -east * np.cos(pa) + north * np.sin(pa)
    return (u / a) ** 2 + (v / b) ** 2 <= 1.0


def make_segmentation(stack, threshold=3.0, aperture=None, level=0.01):
    """Label image on the stack grid, the label of the target region, and a dict describing it.

    threshold     detection threshold for all sources, in sigma of the stacked image
    level         the target region is the part of its segment brighter than level x its peak
                  (never fainter than the detection threshold); 0 keeps the whole segment.
                  The rest of the segment gets its own label, so it is neither counted nor used as sky.
    aperture      (a, b, pa): use this ellipse as the target region instead.
    Without photutils only the ellipse mode works (other sources are then not masked from the sky).
    """
    det = stack["detection"]; edges = stack["edges"]; cell = float(stack["cell"]); sd = float(stack["sigma"])
    nb = det.shape[0]; ic = nb // 2
    c = (edges[:-1] + edges[1:]) / 2
    west, north = np.meshgrid(c, c)
    inside = np.hypot(west, north) < abs(edges[0]) - cell
    seg = np.zeros(det.shape, "i4")
    try:
        from photutils.segmentation import deblend_sources, detect_sources
        npix = max(3, int(round(25.0 / cell ** 2)))
        img = np.nan_to_num(det)
        s = detect_sources(img, threshold * sd, npixels=npix, mask=~inside | ~np.isfinite(det))
        if s is not None:
            s = deblend_sources(img, s, npixels=npix, nlevels=32, contrast=0.001, progress_bar=False)
            seg = s.data.astype("i4")
    except ImportError:
        if aperture is None:
            raise ImportError("automatic segmentation needs photutils (pip install photutils); "
                              "alternatively give the region with --aperture A,B,PA")
    info = dict(sigma=sd, threshold_mjysr=threshold * sd, level_mjysr=np.nan, peak_mjysr=np.nan, mode="aperture")
    if aperture is not None:
        label = int(seg.max()) + 1
        seg[ellipse_mask(edges, *aperture)] = label
    else:
        label = int(seg[ic, ic])
        if label == 0:
            raise RuntimeError("the target is not detected in the stacked image; lower --seg-threshold "
                               "or give the region with --aperture A,B,PA")
        whole = seg == label
        peak = float(np.nanmax(np.where(whole, det, np.nan)))
        cut = max(level * peak, threshold * sd)
        info.update(peak_mjysr=peak, level_mjysr=cut, mode="segment", segment_area_arcsec2=float(whole.sum() * cell ** 2))
        if level > 0:
            from scipy.ndimage import label as cc_label
            comp, _ = cc_label(whole & (np.nan_to_num(det) >= cut))
            if comp.max() > 0:
                k = comp[ic, ic] or int(np.argmax(np.bincount(comp.ravel())[1:]) + 1)
                halo = whole & (comp != k)
                seg[halo] = int(seg.max()) + 1                # outskirts: not target, not sky
    return seg, label, info


# -------------------------------------------------------------------------------------- photometry
def _phot_one(f):
    g = _G
    base = os.path.basename(f)[:-4]
    if base not in g["jac"]:
        return None
    z = np.load(f)
    det = int(os.path.basename(os.path.dirname(f))[1])
    J = g["jac"][base][:4].reshape(2, 2); res = g["jac"][base][4:6]
    Ji = np.linalg.inv(J)
    tx, ty = float(z["xsrc"]) - int(z["x0"]), float(z["ysrc"]) - int(z["y0"])
    im = (z["img"] - z["zodi"]).astype("f8"); var = z["var"].astype("f8"); fl = z["flags"]
    n = im.shape[0]
    yy, xx = np.mgrid[0:n, 0:n].astype("f8")
    good = ((fl & ~SRC_BIT) == 0) & (fl != -1) & np.isfinite(im) & np.isfinite(var) & (var > 0)
    edges = g["edges"]; nb = len(edges) - 1; cell = edges[1] - edges[0]

    def cells(dx, dy):
        e = J[0, 0] * dx + J[0, 1] * dy + res[0]
        nn = J[1, 0] * dx + J[1, 1] * dy + res[1]
        ix = np.floor((-e - edges[0]) / cell).astype(int); iy = np.floor((nn - edges[0]) / cell).astype(int)
        ok = (ix >= 0) & (ix < nb) & (iy >= 0) & (iy < nb)
        return ix, iy, ok

    # fraction of every pixel inside the target region (5x5 sub-pixels)
    ix, iy, ok = cells((xx - tx)[:, :, None, None] + SUB[None, None, None, :], (yy - ty)[:, :, None, None] + SUB[None, None, :, None])
    lab = np.full(ix.shape, -1, "i4"); lab[ok] = g["seg"][iy[ok], ix[ok]]
    w = (lab == g["label"]).mean(axis=(2, 3))
    if w.sum() < 1.0:
        return dict(status="uncovered")
    sky_pix = (lab == 0).all(axis=(2, 3)) & good

    omega = abs(np.linalg.det(J)) * ARCSEC2_SR * 1e9          # MJy/sr * pix -> mJy
    epsf = z["epsf"].astype("f8")
    model = np.zeros_like(im)
    k = g["fitidx"].get(base) if g["fitidx"] is not None else None
    if k is not None:
        ff = g["fitflux"][k] / omega
        for q in g["subtract"]:
            if not np.isfinite(ff[q]):
                continue
            d = Ji @ (np.array(g["src"][q]) - res)
            sx, sy = tx + d[0], ty + d[1]
            if -3.3 <= sx <= n + 2.3 and -3.3 <= sy <= n + 2.3:
                model += ff[q] * psf_image(epsf, sx, sy, im.shape)
    im2 = im - model

    v = im2[sky_pix]
    if v.size < 30:
        return dict(status="nosky")
    for _ in range(5):
        med = np.median(v); sd = 1.4826 * np.median(np.abs(v - med))
        v = v[np.abs(v - med) < 3 * max(sd, 1e-12)]
    sky = np.median(v); sky_err = 1.2533 * sd / np.sqrt(v.size)

    # template (stacked image) at the pixel centres, to correct for flagged pixels inside the region
    ix, iy, ok = cells(xx - tx, yy - ty)
    T = np.zeros_like(im)
    tmpl = g["tmpl"].get(det, g["tmpl"][0])
    T[ok] = tmpl[iy[ok], ix[ok]]
    T = np.clip(np.nan_to_num(T), 0, None)
    tot, got = (w * T).sum(), (w * T * good).sum()
    c = tot / got if got > 0 else np.inf
    if not c <= g["cmax"]:
        return dict(status="masked")
    wg = np.where(good, w, 0.0)
    flux = (wg * np.where(good, im2 - sky, 0.0)).sum() * c * omega
    err = np.sqrt((wg ** 2 * np.where(good, var, 0.0)).sum() + (wg.sum() * sky_err) ** 2) * c * omega
    return dict(status="ok", file=base, det=det, wl=float(z["wl"]), bw=float(z["bw"]), flux=flux, err=err,
                npix=float(w.sum()), corr=float(c), sky=float(sky), nsky=int(v.size),
                removed=float((wg * model).sum() * c * omega), psf_frac=float((w * psf_image(epsf, tx, ty, im.shape)).sum()))


def run_segphot(outdir, aperture=None, threshold=3.0, level=0.01, subtract_neighbours=True, cell=None, cmax=1.25,
                nproc=8, fit_file="fit.npz"):
    """Segmentation photometry of the target on all stamps. Writes segmap.npz and segphot.npz.

    segphot.npz has the layout of fit.npz (one source, 'target'), so spectrum.extract_spectrum reads it.
    """
    stack = build_stack(outdir, cell=cell, nproc=nproc)
    seg, label, sinfo = make_segmentation(stack, threshold=threshold, aperture=aperture, level=level)
    edges = stack["edges"]; cellv = float(stack["cell"])
    np.savez_compressed(os.path.join(outdir, "segmap.npz"), seg=seg, edges=edges, cell=cellv, target_label=label,
                        detection=stack["detection"], sigma=stack["sigma"],
                        **{f"D{d}": stack[f"D{d}"] for d in range(1, 7) if f"D{d}" in stack})
    region = seg == label
    _G.clear()
    _G.update(jac=read_jacobians(outdir), seg=seg, label=label, edges=edges, cmax=cmax, fitidx=None, subtract=[], src=[],
              tmpl={0: stack["detection"], **{d: stack[f"D{d}"] for d in range(1, 7) if f"D{d}" in stack}})
    n_sub = 0
    fpath = os.path.join(outdir, fit_file)
    if subtract_neighbours and os.path.exists(fpath):
        fz = np.load(fpath)
        nb = len(edges) - 1
        ix = np.floor((-fz["east"] - edges[0]) / cellv).astype(int); iy = np.floor((fz["north"] - edges[0]) / cellv).astype(int)
        inmap = (ix >= 0) & (ix < nb) & (iy >= 0) & (iy < nb)
        inside = np.zeros(len(ix), bool); inside[inmap] = region[iy[inmap], ix[inmap]]
        sub = [q for q in range(len(ix)) if not inside[q] and q != int(fz["icenter"])]
        _G.update(fitidx={f: i for i, f in enumerate(fz["files"])}, fitflux=fz["flux"], subtract=sub,
                  src=list(zip(fz["east"], fz["north"])))
        n_sub = len(sub)
    files = sorted(f for f in glob.glob(os.path.join(outdir, "stamps", "D*", "*.npz")) if not f.endswith(".tmp.npz"))
    with mp.get_context("fork").Pool(nproc) as p:
        res = [r for r in p.imap_unordered(_phot_one, files, chunksize=32) if r is not None]
    ok = sorted([r for r in res if r["status"] == "ok"], key=lambda r: r["file"])
    if not ok:
        raise RuntimeError("segmentation photometry failed on every exposure")
    g = lambda k: np.array([r[k] for r in ok])
    one = np.ones(len(ok))
    np.savez_compressed(os.path.join(outdir, "segphot.npz"), files=g("file"), det=g("det"), wl=g("wl"), bw=g("bw"),
                        flux=g("flux")[:, None], err=g("err")[:, None], chi2=one, ndof=one, tfrac=one,
                        names=np.array(["target"]), icenter=0, east=np.zeros(1), north=np.zeros(1),
                        npix=g("npix"), corr=g("corr"), sky=g("sky"), removed=g("removed"), psf_frac=g("psf_frac"))
    cnt = {s: sum(r["status"] == s for r in res) for s in ("ok", "masked", "nosky", "uncovered")}
    return dict(counts=cnt, n_stamps=len(files), cell=cellv, n_segments=int(len(np.unique(seg)) - 1), seg=sinfo,
                area_arcsec2=float(region.sum() * cellv ** 2), area_pix=float(region.sum() * cellv ** 2 / PIX ** 2),
                n_subtracted=n_sub, psf_frac=float(np.median(g("psf_frac"))),
                removed_frac=float(np.median(g("removed")) / max(np.median(g("flux")), 1e-12)))


def plot_seg_check(outdir, out_file="seg_check.png"):
    """Detection image, segmentation map and the target region."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = np.load(os.path.join(outdir, "segmap.npz"))
    det, seg, ed, lab = z["detection"], z["seg"], z["edges"], int(z["target_label"])
    c = (ed[:-1] + ed[1:]) / 2; ext = [ed[0], ed[-1], ed[0], ed[-1]]
    reg = (seg == lab).astype(float)
    r = np.hypot(*np.meshgrid(c, c))[seg == lab].max() if reg.any() else 20.0
    zoom = float(np.clip(2.5 * r, 25, abs(ed[0])))
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.2))
    vmax = max(np.nanpercentile(det, 99.5), 5 * float(z["sigma"]))
    ax[0].imshow(det, origin="lower", extent=ext, cmap="gray_r", vmin=-0.05 * vmax, vmax=vmax, interpolation="nearest")
    ax[0].set_title("stacked detection image")
    rng = np.random.default_rng(5)
    cmap = matplotlib.colors.ListedColormap(np.vstack([[1, 1, 1], rng.uniform(0.3, 0.95, (int(seg.max()) + 1, 3))]))
    for a, L in ((ax[1], abs(ed[0])), (ax[2], zoom)):
        a.imshow(seg, origin="lower", extent=ext, cmap=cmap, interpolation="nearest", vmin=0, vmax=int(seg.max()) + 1)
        a.set_xlim(-L, L); a.set_ylim(-L, L)
    for a in ax:
        a.contour(c, c, reg, levels=[0.5], colors="r", linewidths=1.6)
        a.plot(0, 0, "+", color="r" if a is ax[0] else "k", ms=12, mew=1.2)
        a.set_xlabel("<- East   arcsec   West ->"); a.set_ylabel("North (arcsec)")
    ax[1].set_title("segmentation map (red: target region)"); ax[2].set_title(f"zoom; region = {reg.sum() * float(z['cell']) ** 2 / PIX ** 2:.1f} pixels")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, out_file), dpi=110); plt.close(fig)

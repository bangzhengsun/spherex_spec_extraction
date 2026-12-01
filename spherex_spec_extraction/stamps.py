"""Download small stamps around one sky position from SPHEREx Level 2 images on AWS S3.

Only the bytes that are needed are fetched with HTTP Range requests; no full image (about
66 MB each) is downloaded. For every exposure one compressed .npz is written holding

  img, var, zodi   float32 (N, N)   IMAGE, VARIANCE, ZODI stamps (NaN outside the detector)
  flags            int32   (N, N)   FLAGS stamp (-1 outside the detector)
  x0, y0                            0-based detector pixel of stamp[0, 0]
  xsrc, ysrc                        0-based detector pixel of the target (float)
  wl, bw                            wavelength / bandwidth [um] at the target pixel
  wave_x, wave_y, wave_values       the wavelength lookup table of the exposure
  epsf             float32 (33, 33) ePSF of the detector zone the target falls in (5x oversampled)
  epsf_md5, epsf_meta               hash and zone metadata of that ePSF
  header                            primary + IMAGE header text
  uri
"""
import csv
import hashlib
import io
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
from astropy.io import fits
from astropy.wcs import WCS

try:                                                   # astropy >= 7
    from astropy.io.fits.hdu.compressed._codecs import Rice1
except ImportError:                                    # astropy 5.3 - 6.x
    from astropy.io.fits._tiled_compression.codecs import Rice1

BUCKET = "https://nasa-irsa-spherex.s3.amazonaws.com/"
ARCHIVE_PREFIX = "ibe/data/spherex/"
NPIX = 2040
PLANE = NPIX * NPIX * 4                                # bytes of one uncompressed float32 layer
BLK = 2880
EPSF_ROW = 8752
_tl = threading.local()

MANIFEST_COLUMNS = ["file", "det", "did", "status", "mjd", "exptime", "xsrc", "ysrc", "wl", "bw", "img_c", "zodi_c",
                    "var_c", "flag_c", "psf_fwhm", "l2dqa", "zone", "epsf_md5", "error"]
_ALT_W = re.compile(r"^(WCSAXES|WCSNAME|CNAME\d|CRPIX\d|CDELT\d|CUNIT\d|CTYPE\d|CRVAL\d|PV\d_\d|PS\d_\d)W$")


def _session():
    if not hasattr(_tl, "s"):
        _tl.s = requests.Session()
    return _tl.s


def _range(url, a, b, tries=7):
    for i in range(tries):
        try:
            r = _session().get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=90)
            if r.status_code in (200, 206) and len(r.content) == b - a + 1:
                return r.content
            raise IOError(f"HTTP {r.status_code}, {len(r.content)} bytes")
        except Exception:
            if i == tries - 1:
                raise
            _tl.s = requests.Session()
            time.sleep(1.5 * (i + 1))


def _read_header(url, off, guess):
    """Return (Header, header_length_bytes, raw bytes fetched starting at off)."""
    buf = _range(url, off, off + guess - 1)
    while True:
        for j in range(0, len(buf), 80):
            if buf[j:j + 80].rstrip() == b"END":
                hlen = ((j + 80 + BLK - 1) // BLK) * BLK
                if len(buf) < hlen:
                    buf += _range(url, off + len(buf), off + hlen - 1)
                return fits.Header.fromstring(buf[:hlen].decode("ascii", "replace")), hlen, buf
        buf += _range(url, off + len(buf), off + len(buf) + 4 * BLK - 1)


def sky_wcs(hdr):
    """Celestial WCS of a SPHEREx IMAGE header (the alternate 'W' wavelength WCS is stripped)."""
    h = hdr.copy()
    for k in list(h.keys()):
        if _ALT_W.match(k):
            del h[k]
    return WCS(h)


def interp_wavelength(wave_x, wave_y, wave_values, x, y):
    """Bilinear interpolation of the WCS-WAVE table at 0-based detector pixel (x, y) -> (wavelength, bandwidth)."""
    fx, fy = x + 1, y + 1                                  # control points are 1-based FITS pixels
    i = int(np.clip(np.searchsorted(wave_x, fx) - 1, 0, len(wave_x) - 2))
    j = int(np.clip(np.searchsorted(wave_y, fy) - 1, 0, len(wave_y) - 2))
    tx = (fx - wave_x[i]) / (wave_x[i + 1] - wave_x[i]); ty = (fy - wave_y[j]) / (wave_y[j + 1] - wave_y[j])
    v = wave_values                                        # numpy shape (ny, nx, 2)
    return ((1 - tx) * (1 - ty) * v[j, i] + tx * (1 - ty) * v[j, i + 1]
            + (1 - tx) * ty * v[j + 1, i] + tx * ty * v[j + 1, i + 1])


def _float_stamp(url, doff, x0, x1, y0, y1):
    raw = _range(url, doff + y0 * NPIX * 4, doff + (y1 + 1) * NPIX * 4 - 1)
    return np.frombuffer(raw, ">f4").reshape(y1 - y0 + 1, NPIX)[:, x0:x1 + 1].astype("f4")


def fetch_stamp(row, outdir, ra, dec, half):
    """Fetch and store the stamp of one exposure. `row` is one entry of irsa.find_exposures()."""
    uri = row["uri"]
    key = uri.split(ARCHIVE_PREFIX, 1)[1]
    url = BUCKET + key
    det = int(row["energy_bandpassname"][-1])
    base = os.path.basename(key)[:-5]
    out = os.path.join(outdir, "stamps", f"D{det}", base + ".npz")
    rec = dict(file=base, det=det, did=row["obs_publisher_did"], status="ok")
    if os.path.exists(out):
        rec["status"] = "exists"
        return rec

    # primary + IMAGE header (WCS)
    ph, plen, _ = _read_header(url, 0, BLK)
    ih, ilen, _ = _read_header(url, plen, 10 * BLK)
    if not (ih["NAXIS1"] == NPIX and ih["NAXIS2"] == NPIX and ih["BITPIX"] == -32):
        raise ValueError("unexpected IMAGE layout")
    img_doff = plen + ilen
    size = int(row["contentlength"])

    xs, ys = sky_wcs(ih).all_world2pix(ra, dec, 0)
    xs, ys = float(xs), float(ys)
    rec.update(xsrc=xs, ysrc=ys, mjd=ih.get("MJD-AVG"), exptime=ih.get("XPOSURE"),
               psf_fwhm=ih.get("PSF_FWHM"), l2dqa=ih.get("L2DQAFLG"))
    ix, iy = int(round(xs)), int(round(ys))
    if not (0 <= ix < NPIX and 0 <= iy < NPIX):
        rec["status"] = "outside"
        return rec
    X0, Y0 = ix - half, iy - half                          # stamp origin (may be < 0)
    x0, x1 = max(X0, 0), min(ix + half, NPIX - 1)
    y0, y1 = max(Y0, 0), min(iy + half, NPIX - 1)
    n = 2 * half + 1
    sl = (slice(y0 - Y0, y1 - Y0 + 1), slice(x0 - X0, x1 - X0 + 1))

    def place(a, fill, dt):
        full = np.full((n, n), fill, dt)
        full[sl] = a
        return full

    img = place(_float_stamp(url, img_doff, x0, x1, y0, y1), np.nan, "f4")

    # FLAGS: Rice-compressed, one tile per detector row
    f_hoff = img_doff + PLANE
    fh, flen, fbuf = _read_header(url, f_hoff, 6 * BLK + NPIX * 8)
    if not (fh.get("ZCMPTYPE") == "RICE_1" and fh["ZTILE1"] == NPIX and fh.get("ZTILE2", 1) == 1
            and fh["NAXIS1"] == 8 and fh["NAXIS2"] == NPIX and fh["ZBITPIX"] == 32):
        raise ValueError("unexpected FLAGS layout")
    f_doff = f_hoff + flen
    tab = fbuf[flen:flen + NPIX * 8]
    if len(tab) < NPIX * 8:
        tab += _range(url, f_doff + len(tab), f_doff + NPIX * 8 - 1)
    desc = np.frombuffer(tab, ">i4").reshape(NPIX, 2)
    theap = fh.get("THEAP", NPIX * 8)
    d = desc[y0:y1 + 1]
    a, b = int(d[:, 1].min()), int((d[:, 1] + d[:, 0]).max())
    heap = _range(url, f_doff + theap + a, f_doff + theap + b - 1)
    codec = Rice1(blocksize=int(fh.get("ZVAL1", 32)), bytepix=int(fh.get("ZVAL2", 4)), tilesize=NPIX)
    frows = np.array([np.asarray(codec.decode(np.frombuffer(heap[o - a:o - a + m], "u1"))).astype("i4") for m, o in d])
    flags = place(frows[:, x0:x1 + 1], -1, "i4")

    # VARIANCE and ZODI follow the FLAGS heap; header lengths are read, not assumed
    fdata = NPIX * 8 + fh["PCOUNT"]
    v_hoff = f_doff + ((fdata + BLK - 1) // BLK) * BLK
    vh, vlen, _ = _read_header(url, v_hoff, 4 * BLK)
    if vh.get("EXTNAME") != "VARIANCE":
        raise ValueError("VARIANCE not where expected")
    v_doff = v_hoff + vlen
    z_hoff = v_doff + PLANE
    zh, zlen, _ = _read_header(url, z_hoff, 4 * BLK)
    if zh.get("EXTNAME") != "ZODI":
        raise ValueError("ZODI not where expected")
    z_doff = z_hoff + zlen
    var = place(_float_stamp(url, v_doff, x0, x1, y0, y1), np.nan, "f4")
    zodi = place(_float_stamp(url, z_doff, x0, x1, y0, y1), np.nan, "f4")

    # ePSF: the zone grid differs between files (e.g. 21x21 or 11x41), so read it from the table
    e_hoff = z_doff + PLANE
    eh, elen, ebuf = _read_header(url, e_hoff, 2 * BLK + 40)
    if not (eh.get("EXTNAME") == "EPSF" and eh["NAXIS1"] == EPSF_ROW and eh["TFORM11"] == "1089D"):
        raise ValueError("unexpected EPSF layout")
    e_doff = e_hoff + elen
    r0 = ebuf[elen:elen + 40]
    if len(r0) < 40:
        r0 = _range(url, e_doff, e_doff + 39)
    xw, yw = np.frombuffer(r0[16:24], ">f4").tolist()
    nx, ny = int(round(NPIX / xw)), int(round(NPIX / yw))
    if nx * ny != eh["NAXIS2"]:
        raise ValueError(f"ePSF grid {nx}x{ny} does not match {eh['NAXIS2']} rows")
    binx = int(np.clip(xs // xw, 0, nx - 1)); biny = int(np.clip(ys // yw, 0, ny - 1))
    zone = biny * nx + binx
    erow = _range(url, e_doff + zone * EPSF_ROW, e_doff + (zone + 1) * EPSF_ROW - 1)
    em = dict(zip(["binx", "biny"], np.frombuffer(erow[:8], ">i4").tolist()))
    em.update(zip(["xcenter", "ycenter", "xwidth", "ywidth"], np.frombuffer(erow[8:24], ">f4").tolist()))
    em["nstar"] = int(np.frombuffer(erow[24:28], ">i4")[0])
    em.update(zip(["neff_mean", "cwave", "cband"], np.frombuffer(erow[28:40], ">f4").tolist()))
    em.update(nx=nx, ny=ny, oversample=int(eh.get("OVSMPX", 5)))
    if not (em["binx"] == binx and em["biny"] == biny):
        raise ValueError(f"ePSF zone mismatch {em} for {xs:.1f},{ys:.1f}")
    epsf = np.frombuffer(erow[40:], ">f8").reshape(33, 33).astype("f4")
    md5 = hashlib.md5(erow[40:]).hexdigest()

    # wavelength lookup table: last HDU of the file
    w_hoff = e_doff + ((eh["NAXIS1"] * eh["NAXIS2"] + BLK - 1) // BLK) * BLK
    if w_hoff != size - 2 * BLK:
        raise ValueError("WCS-WAVE not where expected")
    wraw = _range(url, w_hoff, size - 1)
    wt = fits.open(io.BytesIO(fits.PrimaryHDU().header.tostring().encode() + wraw))[1].data
    wx, wy, wv = np.array(wt["X"][0], "f8"), np.array(wt["Y"][0], "f8"), np.array(wt["VALUES"][0], "f8")
    wlbw = interp_wavelength(wx, wy, wv, xs, ys)
    rec.update(wl=float(wlbw[0]), bw=float(wlbw[1]), epsf_md5=md5, zone=zone,
               img_c=float(img[half, half]), zodi_c=float(zodi[half, half]),
               var_c=float(var[half, half]), flag_c=int(flags[half, half]))

    tmp = out + ".tmp.npz"
    np.savez_compressed(tmp, img=img, var=var, zodi=zodi, flags=flags, x0=X0, y0=Y0, xsrc=xs, ysrc=ys,
                        wl=wlbw[0], bw=wlbw[1], wave_x=wx, wave_y=wy, wave_values=wv.astype("f4"),
                        epsf=epsf, epsf_md5=md5, epsf_meta=json.dumps(em), uri=uri,
                        header=ph.tostring(sep="\n") + "\n" + ih.tostring(sep="\n"))
    os.replace(tmp, out)
    return rec


def download_stamps(rows, outdir, ra, dec, half=20, workers=12, progress=print):
    """Download stamps for all exposures in `rows`; resumable (existing stamps are skipped).

    Writes <outdir>/stamps/D{1..6}/*.npz and appends to <outdir>/manifest.csv. Returns status counts.
    """
    for d in range(1, 7):
        os.makedirs(os.path.join(outdir, "stamps", f"D{d}"), exist_ok=True)
    mpath = os.path.join(outdir, "manifest.csv")
    new = not os.path.exists(mpath)
    cnt = dict(ok=0, exists=0, outside=0, error=0)
    t0 = time.time()
    with open(mpath, "a", newline="") as mf, ThreadPoolExecutor(workers) as ex:
        mw = csv.DictWriter(mf, MANIFEST_COLUMNS)
        if new:
            mw.writeheader()
        futs = {ex.submit(fetch_stamp, r, outdir, ra, dec, half): r for r in rows}
        for k, f in enumerate(as_completed(futs), 1):
            r = futs[f]
            try:
                rec = f.result()
            except Exception as exc:
                rec = dict(file=os.path.basename(r["uri"])[:-5], det=r["energy_bandpassname"][-1],
                           did=r["obs_publisher_did"], status="error", error=repr(exc)[:300])
            cnt[rec["status"]] += 1
            if rec["status"] != "exists":
                mw.writerow(rec); mf.flush()
            if progress and (k % max(500, len(rows) // 10) == 0 or k == len(rows)):
                el = time.time() - t0
                progress(f"  stamps {k}/{len(rows)}  {cnt}  {el:.0f}s elapsed, ~{el / k * (len(rows) - k) / 60:.1f} min left")
    return cnt

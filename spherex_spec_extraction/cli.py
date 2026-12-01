"""Command line: RA, Dec -> stamps from AWS -> joint PSF fit -> 102-channel spectrum."""
import argparse
import csv
import os
import sys
import time

from . import __version__
from .geometry import compute_jacobians
from .irsa import find_exposures, query_catalogs
from .plots import plot_fit_check, plot_spectrum
from .psffit import run_fit
from .sources import build_sources, read_user_catalog, write_sources
from .spectrum import extract_spectrum
from .stamps import download_stamps


def _write_csv(path, rows):
    if not rows:
        open(path, "w").close()
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader(); w.writerows(rows)


def _read_csv(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) and os.path.getsize(path) else []


def run(ra, dec, outdir, catalog=None, half=20, workers=12, nproc=8, rfit=9.0, limit=0, epoch=2025.9,
        gmax=21.2, w1max=18.6, redo=False, log=print):
    """Run the whole pipeline; every step is skipped when its output already exists (unless redo)."""
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    p = lambda name: os.path.join(outdir, name)
    need = lambda name: redo or not os.path.exists(p(name))

    log(f"[1/6] exposures covering RA={ra:.6f} Dec={dec:+.6f}")
    if need("image_list.csv"):
        _write_csv(p("image_list.csv"), find_exposures(ra, dec))
    rows = _read_csv(p("image_list.csv"))
    if not rows:
        raise SystemExit("no SPHEREx Level 2 exposure covers this position")
    by = {}
    for r in rows:
        by[r["energy_bandpassname"][-2:]] = by.get(r["energy_bandpassname"][-2:], 0) + 1
    log(f"      {len(rows)} exposures: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
    if limit and limit < len(rows):
        rows = rows[::max(1, len(rows) // limit)]
        log(f"      --limit: using {len(rows)} of them")

    log(f"[2/6] stamps ({2 * half + 1}x{2 * half + 1} pixels) by byte range from the AWS bucket")
    cnt = download_stamps(rows, outdir, ra, dec, half=half, workers=workers, progress=log)
    log(f"      {cnt}")
    if cnt["ok"] + cnt["exists"] == 0:
        raise SystemExit("no stamp could be downloaded")

    log("[3/6] local pixel-to-sky transform of every stamp")
    n = compute_jacobians(outdir, ra, dec, nproc=nproc)
    log(f"      {n} stamps")

    log("[4/6] source list (target + neighbours)")
    radius = (half + 3.3) * 6.2 / 3600.0
    if need("catalog_gaia.csv") or need("catalog_catwise.csv"):
        cats = query_catalogs(ra, dec, radius)
        _write_csv(p("catalog_gaia.csv"), cats["gaia"]); _write_csv(p("catalog_catwise.csv"), cats["catwise"])
    user = read_user_catalog(catalog) if catalog else []
    srcs = build_sources(ra, dec, _read_csv(p("catalog_gaia.csv")), _read_csv(p("catalog_catwise.csv")), user,
                         rmax=radius * 3600.0, gmax=gmax, w1max=w1max, epoch=epoch)
    write_sources(srcs, p("sources.csv"))
    log(f"      {len(srcs)} sources: " + ", ".join(f"{k} {sum(s['src'] == k for s in srcs)}" for k in ("user", "gaia", "catwise")))

    log(f"[5/6] joint PSF fit (fit radius {rfit:g} pixels)")
    info = run_fit(outdir, rfit=rfit, nproc=nproc)
    log(f"      fitted {info['n_fitted']} of {info['n_stamps']} stamps; median chi2/dof per detector: "
        + ", ".join(f"D{d} {v:.2f}" for d, v in info["chi2nu"].items()))

    log("[6/6] spectrum and figures")
    spec = extract_spectrum(outdir)
    plot_spectrum(outdir, title=f"SPHEREx spectrum at RA={ra:.5f} Dec={dec:+.5f}  ({info['n_fitted']} exposures)")
    plot_fit_check(outdir)
    nch = sum(1 for r in spec if r["n_used"] >= 1)
    log(f"      {nch} of 102 channels measured -> {p('spectrum.csv')}")
    log(f"done in {(time.time() - t0) / 60:.1f} min")
    return spec


def main(argv=None):
    ap = argparse.ArgumentParser(prog="spherex-spec",
                                 description="Extract a SPHEREx spectrum at a sky position by joint PSF fitting of Level 2 image stamps.")
    ap.add_argument("ra", type=float, help="right ascension, degrees (ICRS)")
    ap.add_argument("dec", type=float, help="declination, degrees (ICRS)")
    ap.add_argument("-o", "--out", default=None, help="output directory (default: spherex_<ra>_<dec>)")
    ap.add_argument("--catalog", default=None, help="CSV with 'ra','dec' [deg] of sources whose positions should be used "
                                                    "instead of Gaia/CatWISE (e.g. from high-resolution imaging)")
    ap.add_argument("--half", type=int, default=20, help="stamp half-size in pixels (default 20 -> 41x41 pixels, 4.2')")
    ap.add_argument("--rfit", type=float, default=9.0, help="radius of the fit region in pixels (default 9)")
    ap.add_argument("--workers", type=int, default=12, help="parallel download threads (default 12)")
    ap.add_argument("--nproc", type=int, default=8, help="processes for fitting (default 8)")
    ap.add_argument("--limit", type=int, default=0, help="use only about N exposures (quick tests)")
    ap.add_argument("--epoch", type=float, default=2025.9, help="epoch for Gaia proper motions (default 2025.9)")
    ap.add_argument("--gmax", type=float, default=21.2, help="faint limit for Gaia neighbours, G mag (default 21.2)")
    ap.add_argument("--w1max", type=float, default=18.6, help="faint limit for CatWISE neighbours, W1 Vega mag (default 18.6)")
    ap.add_argument("--redo", action="store_true", help="repeat the queries even if their outputs exist")
    ap.add_argument("--version", action="version", version=__version__)
    a = ap.parse_args(argv)
    if a.rfit > a.half - 2:
        ap.error("--rfit must be at least 2 pixels smaller than --half")
    out = a.out or f"spherex_{a.ra:.4f}_{a.dec:+.4f}"
    run(a.ra, a.dec, out, catalog=a.catalog, half=a.half, workers=a.workers, nproc=a.nproc, rfit=a.rfit,
        limit=a.limit, epoch=a.epoch, gmax=a.gmax, w1max=a.w1max, redo=a.redo)


if __name__ == "__main__":
    sys.exit(main())

"""Diagnostic figures: the extracted spectrum and the quality of the joint fit."""
import os

import numpy as np

DET_COLORS = ["#3b6fb6", "#2a9d8f", "#6a994e", "#e09f3e", "#e76f51", "#9b2c2c"]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_spectrum(outdir, spectrum_file="spectrum.csv", out_file="spectrum.png", title=""):
    plt = _plt()
    s = np.genfromtxt(os.path.join(outdir, spectrum_file), delimiter=",", names=True)
    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for d in range(1, 7):
        m = (s["det"] == d) & np.isfinite(s["flux_uJy"])
        a.errorbar(s["wl_um"][m], s["flux_uJy"][m], s["err_uJy"][m], fmt="o", ms=4.5, lw=.9, color=DET_COLORS[d - 1],
                   mec="k", mew=.3, label=f"D{d}")
        b.step(s["wl_um"][s["det"] == d], s["n_used"][s["det"] == d], where="mid", color=DET_COLORS[d - 1])
    a.axhline(0, color="0.6", lw=.7); a.set_ylabel(r"Flux density ($\mu$Jy)"); a.grid(alpha=.25); a.legend(ncol=6, fontsize=9)
    a.set_title(title or "SPHEREx spectrum (joint PSF fit)")
    b.set_ylabel("exposures / channel"); b.set_xlabel(r"Wavelength ($\mu$m)"); b.grid(alpha=.25); b.set_xlim(0.7, 5.05)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, out_file), dpi=120); plt.close(fig)


def plot_fit_check(outdir, fit_file="fit.npz", stack_file="fitstack.npz", out_file="fit_check.png"):
    """Sky-aligned median stacks of data, model and residual per detector, and the chi-square distribution."""
    plt = _plt()
    z = np.load(os.path.join(outdir, stack_file)); f = np.load(os.path.join(outdir, fit_file))
    ed = z["edges"]; ext = [ed[0], ed[-1], ed[0], ed[-1]]
    ic = int(f["icenter"]); oe, on = f["east"] - f["east"][ic], f["north"] - f["north"][ic]
    dets = [d for d in range(1, 7) if f"data{d}" in z.files]
    fig, ax = plt.subplots(3, len(dets) + 1, figsize=(3.1 * (len(dets) + 1), 9.4), squeeze=False)
    lim = min(60.0, abs(ed[0]))
    for j, d in enumerate(dets):
        vmax = max(3 * np.nanpercentile(np.abs(z[f"resid{d}"]), 90), np.nanpercentile(z[f"data{d}"], 99.5) * 0.6, 1e-4)
        rmax = max(np.nanpercentile(np.abs(z[f"resid{d}"]), 99), 1e-4)
        for i, (key, ttl, kw) in enumerate([("data", "data", dict(cmap="gray_r", vmin=-0.1 * vmax, vmax=vmax)),
                                            ("model", "model", dict(cmap="gray_r", vmin=-0.1 * vmax, vmax=vmax)),
                                            ("resid", "residual", dict(cmap="RdBu_r", vmin=-rmax, vmax=rmax))]):
            a = ax[i, j]
            a.imshow(z[f"{key}{d}"], origin="lower", extent=ext, interpolation="nearest", **kw)
            a.plot(0, 0, "+", color="r" if i < 2 else "k", ms=11, mew=1.1)
            if i == 1:
                a.scatter(-oe, on, s=14, fc="none", ec="#d95f02", lw=.5)
            a.set_xlim(-lim, lim); a.set_ylim(-lim, lim); a.set_title(f"D{d} {ttl}", fontsize=10); a.tick_params(labelsize=7)
    red = f["chi2"] / np.maximum(f["ndof"], 1)
    a = ax[0, -1]
    for d in dets:
        a.hist(red[f["det"] == d], bins=np.linspace(0.4, 2.6, 56), histtype="step", color=DET_COLORS[d - 1],
               label=f"D{d} ({np.median(red[f['det'] == d]):.2f})")
    a.axvline(1, color="0.5", lw=.8); a.set_title("chi2 / dof per exposure", fontsize=10); a.legend(fontsize=7, title="median", title_fontsize=7)
    a = ax[1, -1]
    k = np.argsort(np.hypot(oe, on))[:12]
    a.axis("off")
    a.text(0, 1, "nearest fitted sources\n(offset east, north in arcsec)\n\n" + "\n".join(
        f"{str(f['names'][i])[:18]:18s} {oe[i]:+6.1f} {on[i]:+6.1f}" for i in k), va="top", family="monospace", fontsize=7.5)
    ax[2, -1].axis("off")
    ax[2, -1].text(0, 1, "north up, east left\noffsets in arcsec from the fitted source\n+ fitted source   o other sources\n"
                   f"\n{len(red)} exposures fitted", va="top", fontsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, out_file), dpi=110); plt.close(fig)

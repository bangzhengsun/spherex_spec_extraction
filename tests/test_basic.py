import numpy as np

from spherex_spec_extraction.psffit import median_grid, psf_image
from spherex_spec_extraction.sources import build_sources
from spherex_spec_extraction.spectrum import combine, load_channels
from spherex_spec_extraction.stamps import interp_wavelength


def _gauss_epsf(fwhm_pix=1.3):
    y, x = np.mgrid[-16:17, -16:17] / 5.0
    g = np.exp(-0.5 * (x ** 2 + y ** 2) / (fwhm_pix / 2.355) ** 2)
    return g / g.sum()


def test_psf_image_is_normalised_and_centred():
    epsf = _gauss_epsf()
    for sx, sy in [(20.0, 20.0), (20.37, 19.61), (12.5, 27.5)]:
        p = psf_image(epsf, sx, sy, (41, 41))
        assert abs(p.sum() - 1) < 0.02
        yy, xx = np.mgrid[0:41, 0:41]
        assert abs((p * xx).sum() / p.sum() - sx) < 0.03 and abs((p * yy).sum() / p.sum() - sy) < 0.03


def test_combine_weighted_mean_and_clipping():
    rng = np.random.default_rng(1)
    e = np.full(200, 0.5); f = 3.0 + rng.normal(0, 0.5, 200)
    f[:3] = 50.0                                             # outliers
    mu, err, chi2n, n, ntot = combine(f, e)
    assert abs(mu - 3.0) < 0.15 and n == 197 and ntot == 200
    assert 0.02 < err < 0.06 and 0.7 < chi2n < 1.4
    mu2, err2, c2, n2, _ = combine(np.array([1.0, 3.0]), np.array([1.0, 1.0]))    # few points: plain weighted mean
    assert mu2 == 2.0 and n2 == 2 and abs(err2 - 1.0) < 1e-9
    mu1, err1, c1, n1, _ = combine(np.array([4.0]), np.array([0.5]))
    assert mu1 == 4.0 and err1 == 0.5 and np.isnan(c1) and n1 == 1
    assert np.isnan(combine(np.array([np.nan]), np.array([1.0]))[0])


def test_channels_table():
    ch = load_channels()
    assert len(ch) == 102 and {c["det"] for c in ch} == {1, 2, 3, 4, 5, 6}
    assert 0.74 < min(c["wl"] for c in ch) < 0.76 and 4.9 < max(c["wl"] for c in ch) < 5.0


def test_build_sources_priority_and_merging():
    ra, dec = 150.0, 2.0
    a = lambda e, n: (ra + e / 3600 / np.cos(np.deg2rad(dec)), dec + n / 3600)
    gaia = [dict(ra=a(20, 0)[0], dec=a(20, 0)[1], phot_g_mean_mag="15", pmra="", pmdec=""),
            dict(ra=a(0.5, 0)[0], dec=a(0.5, 0)[1], phot_g_mean_mag="18", pmra="", pmdec=""),     # the target itself
            dict(ra=a(40, 0)[0], dec=a(40, 0)[1], phot_g_mean_mag="22", pmra="", pmdec="")]       # too faint
    catwise = [dict(ra=a(21, 1)[0], dec=a(21, 1)[1], w1mpro="14"),                                 # same as Gaia star
               dict(ra=a(-30, 10)[0], dec=a(-30, 10)[1], w1mpro="16"),
               dict(ra=a(4.2, 3.0)[0], dec=a(4.2, 3.0)[1], w1mpro="16.5")]                         # same as user source
    user = [dict(name="comp", ra=a(4, 3)[0], dec=a(4, 3)[1]), dict(name="me", ra=ra, dec=dec)]
    s = build_sources(ra, dec, gaia, catwise, user)
    assert [o["name"] for o in s] == ["target", "comp", "c001", "c002"]
    assert s[2]["src"] == "gaia" and abs(s[2]["e"] - 20) < 1e-6 and s[3]["src"] == "catwise"


def test_wavelength_interpolation_and_grid():
    wx = np.array([1.0, 1021.0, 2040.0]); wy = np.array([1.0, 2040.0])
    wv = np.zeros((2, 3, 2)); wv[0, :, 0] = 1.0; wv[1, :, 0] = 2.0; wv[..., 1] = 0.03
    wl, bw = interp_wavelength(wx, wy, wv, 500.0, 1019.5)
    assert abs(wl - 1.5) < 1e-6 and abs(bw - 0.03) < 1e-9
    edges = np.arange(-3, 4, 2.0)
    g = median_grid(np.array([-2.0, -2.0, 2.0]), np.array([0.0, 0.0, 0.0]), np.array([1.0, 3.0, 7.0]), edges)
    assert g[1, 2] == 2.0 and g[1, 0] == 7.0                # east is to the left

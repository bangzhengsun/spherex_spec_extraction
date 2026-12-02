Disclaimer: generative AI tool (Anthropic/Claude; Fable 5.2) was used to assist the development of this tool. All results were examined and validated by human. 

# spherex_spec_extraction

Extract a SPHEREx spectrum (0.75-5.0 µm, 102 channels) at any sky position:

```
RA, Dec  ->  find all exposures  ->  download small stamps from AWS  ->  joint PSF fit  ->  spectrum
```

Everything is done from the public Level 2 images. Only the bytes that are needed are read from
the `nasa-irsa-spherex` bucket with HTTP range requests, so no full image (66 MB each) is ever
downloaded. Neighbouring sources are fitted together with the target, so their light is removed
rather than counted.

## Install

```bash
pip install git+https://github.com/bangzhengsun/spherex_spec_extraction.git
```

Requires Python 3.9+, `numpy`, `scipy`, `astropy`, `requests`, `matplotlib`. Linux or macOS
(the fit uses forked worker processes). No AWS account is needed.

## Use

```bash
spherex-spec 150.12630 2.15223 -o my_star
```

or from Python:

```python
from spherex_spec_extraction import run
spectrum = run(150.12630, 2.15223, "my_star")
```

Useful options:

| option | meaning |
|---|---|
| `--catalog FILE.csv` | positions of sources near the target from your own catalogue (columns `ra`, `dec` in degrees, optional `name`). They replace the Gaia/CatWISE positions of the same objects. Use this when you have higher-resolution imaging. |
| `--method seg` | for bright, extended sources: also sum the light inside the segment of the target in a deblended segmentation map of the stacked image (needs `photutils`); written to `spectrum_seg.csv`. The default, `--method psf`, is the joint PSF fit. |
| `--seg-level 0.01` | with `--method seg`: the target region is the part of its segment brighter than this fraction of its peak surface brightness (never fainter than the 3-sigma detection threshold) |
| `--aperture A,B,PA` | with `--method seg`: use an ellipse (semi-axes in arcsec, position angle in degrees east of north) instead of the detected segment |
| `--limit N` | use only about N exposures, for a quick test |
| `--half 20` | stamp half-size in pixels (41x41 pixels = 4.2 arcmin by default) |
| `--rfit 9` | radius of the fit region in pixels |
| `--workers 12`, `--nproc 8` | download threads and fitting processes |

The run is resumable: stamps that already exist are skipped, and the catalogue and exposure
queries are reused unless `--redo` is given.

## Output

All files go to the output directory.

| file | content |
|---|---|
| `spectrum.csv` | the spectrum: `wl_um`, `flux_uJy`, `err_uJy` for the 102 channels, plus detector, channel edges, number of exposures and reduced chi-square |
| `spectrum.png` | plot of the spectrum |
| `fit_check.png` | sky-aligned median of data, model and residual per detector, and the chi-square distribution. Look at this before trusting the spectrum. |
| `sources.csv` | the sources that were fitted, as offsets from the target |
| `fit.npz` | fluxes and errors of every fitted source in every exposure |
| `stamps/` | one small file per exposure: image, variance, zodiacal model, flags, PSF, wavelength table, header |
| `image_list.csv`, `manifest.csv`, `wcs_jacobian.csv`, `catalog_*.csv` | bookkeeping |

Cost depends on how deep the position is:

| | exposures | time | disk |
|---|---|---|---|
| all-sky survey | about 200 | about 1 minute | about 10 MB |
| deep field (ecliptic poles) | about 28,000 | about 70 minutes | about 1 GB |

## Method

1. **Exposures.** IRSA is asked (TAP) for every Level 2 image whose footprint contains the
   position, in all public collections.
2. **Stamps.** For each image the headers, a 41x41 pixel block of the IMAGE, VARIANCE, ZODI and
   FLAGS layers, the PSF of the detector zone and the wavelength lookup table are read by byte
   range. FLAGS is Rice-compressed row by row and is decoded on the fly.
3. **Geometry.** The local pixel-to-sky transform is taken from each exposure's own TAN-SIP WCS.
4. **Sources.** Gaia DR3 (with proper motion) and CatWISE2020 sources around the target are
   merged into one list; positions from `--catalog` take precedence. Sources closer than 5 arcsec
   to each other are merged, because SPHEREx (6.15 arcsec pixels) cannot separate them reliably.
5. **Fit.** In every exposure, `IMAGE - ZODI` inside a 9-pixel radius is modelled as the sum of
   the sources, each the exposure's ePSF at a fixed position with a free flux, plus a tilted
   plane. This is a weighted linear least-squares problem. Pixels flagged for anything other than
   `SOURCE` are masked.
6. **Spectrum.** Each exposure samples one wavelength at the source position. Exposures are
   assigned to the nearest of the 17 channels of their detector and combined with an
   inverse-variance weighted mean (4-sigma clipped when there are at least 5 exposures). Errors
   are inflated by the scatter between exposures when it exceeds the formal errors.

## Checks

**A star at all-sky depth.** 216 exposures, about two per channel. Mean flux around each band
relative to the catalogue photometry: J 1.00, H 1.02, Ks 1.10, W1 0.98, W2 1.02.

![example spectrum](docs/example_spectrum.png)

![fit check](docs/example_fit_check.png)

**A bright extended galaxy with `--method seg`.** 250 exposures at all-sky depth, 65x65 pixel
stamps (`--half 32`). The region (red) is the part of the galaxy's segment brighter than 1% of
its peak in the stacked SPHEREx image; it is about the size of the 2MASS K20 ellipse. The
fluxes are 3-6% below the 2MASS total J, H, Ks fluxes, where the joint PSF fit recovers half.

![extended source example](docs/example_extended.png)

**Faint galaxies in a deep field against JWST/NIRSpec.** Six galaxies of 25-60 µJy at 3.5 µm,
each with more than 20,000 exposures, extracted with source positions from a JWST catalogue
(`--catalog`). Both spectra are divided by their own mean over 1.6-4.4 µm; no fitting is
involved. Between 1.6 and 3.8 µm the shapes agree to 5-8% rms. Absolute fluxes of five isolated
galaxies agree with JWST F356W photometry to within 13%.

![NIRSpec comparison](docs/nirspec_comparison.png)

## Limitations

Please read these before using a spectrum.

- **Tested only at few positions.** One deep-field region near the north ecliptic pole and one star
  at all-sky depth. Behaviour elsewhere is not verified.
- **Blends.** Two sources closer than about one pixel can be given separate fluxes if their
  positions are supplied, and the spectral shapes come out right, but the split of the total flux
  between them can be wrong by tens of percent. Their sum is robust.
- **Extended sources.** The default joint PSF fit models every source as a point, so extended
  sources lose flux and leave ring-shaped residuals (check `fit_check.png`). For bright,
  extended sources use `--method seg` (segmentation map photometry) and check `seg_check.png`.
  It returns all the light inside the region, is not aperture-corrected, and has been tested
  on one galaxy only (see Checks).
- **Bright neighbours.** The PSF model extends to 3.3 pixels (20 arcsec). Wings of bright stars
  beyond that are only absorbed by the tilted background.

## Data

SPHEREx data are served by the NASA/IPAC Infrared Science Archive (IRSA) and mirrored on AWS
Open Data. This code uses the IRSA TAP service for metadata and catalogues (Gaia DR3,
CatWISE2020) and the `nasa-irsa-spherex` bucket for pixels. Please follow the SPHEREx and IRSA
acknowledgement guidelines when publishing results. The table of the 102 spectral channels in
`spherex_spec_extraction/data/` is taken from the SPHEREx `spectral_channels` calibration product.

## Tests

```bash
pip install pytest
pytest
```

## License

BSD 3-Clause, see `LICENSE`.

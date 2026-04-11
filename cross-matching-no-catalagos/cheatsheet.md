# Cross-Matching Cheatsheet

## The Catalogs

### Subaru HSC (`928587.csv`)
A photometric catalog from the **Hyper Suprime-Cam** instrument on the 8.2m Subaru Telescope. It covers a large circular area of the COSMOS field and measures the brightness of ~1.17 million galaxies and stars across 5 optical bands: **g, r, i, z, y**. Photometry is reported as CModel magnitudes, which fit a galaxy light profile model to measure total flux more accurately than simple aperture photometry.

### COSMOSWeb (`COSMOSWeb_mastercatalog_v1_photom_primary.fits`)
A multi-band photometric catalog from the **COSMOS-Web** survey, one of the largest JWST Cycle-1 programs. It covers a tilted rectangular footprint within the COSMOS field and contains ~784K sources measured in **JWST/NIRCam** bands (F115W, F150W, F277W, F444W) and **MIRI** (F770W), plus **HST** (F814W). It also includes HSC model magnitudes for direct comparison with Subaru. Being a JWST catalog, it reaches greater infrared depth and spatial resolution than ground-based surveys.

---

## What is Cross-Matching in Astronomy?

Two telescopes observing the same patch of sky will detect the same physical objects (galaxies, stars) independently, each producing its own catalog with positions and measurements. **Cross-matching** is the process of identifying which entry in catalog A corresponds to the same physical object in catalog B, based on their sky coordinates (RA/Dec).

This is useful because:
- Different telescopes measure different wavelengths — combining them gives a fuller picture of each object.
- You can compare measurements of the same object from different instruments to validate data quality.
- It enables multi-wavelength science: e.g., pairing JWST infrared fluxes with Subaru optical photometry to study galaxy colors, stellar masses, or photometric redshifts.

In practice, a **search radius** (here: 1 arcsecond) defines the maximum allowed distance between two positions for them to be considered the same object. The result is a joined table where each row contains the measurements from both catalogs for one matched source.

---

## The Diagnostic Plots

### `01_separation_histogram.png` — Match Separation Distribution
Shows how far apart (in arcseconds) the matched pairs are. A good cross-match produces a distribution strongly peaked near zero. The median separation here is **0.064 arcsec**, meaning most pairs are essentially at the same position — confirming the matches are real, not accidental.

### `02_sky_distribution.png` — Sky Map of Matched Objects
Scatter plot of matched objects on the sky (RA vs Dec), colored by separation distance. Shows where the matches are spatially distributed and whether any region has systematically larger separations (which could indicate a local astrometric problem).

### `03_astrometric_offsets.png` — RA/Dec Offset Distributions
Three panels: RA offset histogram, Dec offset histogram, and a 2D scatter of (dRA, dDec). Both offsets are centered on zero with no systematic shift, meaning the two catalogs share the same astrometric reference frame. The vast majority of matches fall inside the 0.25 arcsec circle.

### `04_magnitude_comparison_i.png` — i-band Magnitude Cross-Check
Compares the i-band magnitude of the same objects as measured by Subaru (`i_cmodel_mag`) and by COSMOS (`mag_model_hsc-i`, which uses the same HSC instrument). The left panel shows the 1:1 correlation; the right panel shows the residual. A median offset of **-0.061 mag** (tiny) and tight scatter validates both the cross-match and the photometric calibration.

### `05_magnitude_distributions.png` — Magnitude Histograms
Histograms of magnitudes for matched objects in each of the 5 Subaru bands (g, r, i, z, y) plus COSMOS F444W. Useful for understanding the depth and population of the matched sample. The distributions peak around mag 25–26, consistent with the expected survey depths.

### `06_separation_vs_magnitude.png` — Separation vs. Magnitude
Scatter plot of match separation as a function of Subaru i-band magnitude. Faint objects (high magnitude numbers) have noisier position measurements, so they tend to have larger separations. This expected trend confirms the pipeline behaved correctly and was not picking up spurious matches.

### `07_pixel_density_maps.png` — Spatial Density Maps
Side-by-side 2D histograms (log scale) of object density on the sky for: Subaru (blue), COSMOS (red), and the cross-match result (purple). Subaru's circular field of view vs. COSMOS's tilted rectangle is immediately visible. The cross-match density traces the overlap region, explaining why only ~38% of COSMOS objects find a Subaru match.

### `08_crossmatch_overlay.png` — Catalog Footprint Overlay
All three catalogs plotted together: Subaru in gray, COSMOS in light blue, matched objects in red. The red region precisely traces the COSMOS footprint inside Subaru's wider coverage, visually confirming that the unmatched Subaru objects simply lie outside the COSMOS field — not a pipeline failure.

### `09_crossmatch_zoom.png` — Zoomed Field Detail
A 0.10 × 0.10 degree zoom into the field center, showing individual Subaru sources (blue circles) and COSMOS sources (red crosses) at the object level. Green lines connect each matched pair. Useful for visually inspecting match quality at the source level and confirming the 1 arcsec radius is appropriate for the source density.

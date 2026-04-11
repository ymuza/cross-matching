# Cross-Matching Subaru HSC and COSMOSWeb Catalogs

## 1. Overview

This document describes the full procedure used to cross-match two astronomical catalogs covering the COSMOS field:

- **Subaru HSC** catalog (`928587.csv`) -- photometric data from the Subaru Hyper Suprime-Cam
- **COSMOSWeb** master catalog (`COSMOSWeb_mastercatalog_v1_photom_primary.fits`) -- multi-band photometry including JWST data

The cross-matching was performed using the [LSDB](https://docs.lsdb.io/) library with the [hats-import](https://hats-import.readthedocs.io/) pipeline, following the methodology from the [DES-Gaia cross-matching tutorial](https://docs.lsdb.io/en/latest/tutorials/pre_executed/des-gaia.html).

### Key question: Can CSV and FITS catalogs be cross-matched?

**Yes.** LSDB works by first converting any input format (CSV, FITS, Parquet, etc.) into the intermediate **HATS format** (HEALPix-partitioned Parquet files). Once both catalogs are in HATS format, the cross-match is performed identically regardless of the original file format.

---

## 2. Input Catalogs

| Property | Subaru HSC | COSMOSWeb |
|---|---|---|
| **File** | `928587.csv` | `COSMOSWeb_mastercatalog_v1_photom_primary.fits` |
| **Format** | CSV (4.1 GB) | FITS (2.2 GB) |
| **Rows** | 1,168,840 | 784,016 |
| **Total columns** | 542 | 287 |
| **RA column** | `ra` | `ra` |
| **Dec column** | `dec` | `dec` |
| **ID column** | `object_id` | `id` |
| **Field** | COSMOS | COSMOS |
| **Photometric bands** | g, r, i, z, y (HSC) | F115W, F150W, F277W, F444W, F770W, HST-F814W (JWST/HST) + HSC model mags |

---

## 3. Data Preparation Challenges

### 3.1 CSV Header Issue

The Subaru CSV file has a non-standard header where the first line begins with `# `:

```
# object_id,ra,dec,coord,skymap_id,...
```

When using `comment="#"` in pandas, the entire header line is skipped, causing a "columns not found" error. The fix was to create a pre-processed copy with the leading `# ` stripped from the header line.

### 3.2 Memory Constraints (Out-of-Memory Errors)

Both catalogs are too large to load fully into the Dask worker memory (~5 GB limit):

- **Subaru CSV (542 columns)**: Loading all columns caused workers to exceed their memory budget and crash. The solution was to import only 31 essential columns using `CsvReader(usecols=...)`.

- **COSMOS FITS (287 columns, 2.2 GB)**: Even with Dask, the FITS reader loaded the entire file into memory. The solution was to **pre-convert the FITS to a slim Parquet file** (227 MB) containing only 45 selected columns using astropy's memory-mapped reading.

### 3.3 FITS Byte-Order Conversion

FITS files use big-endian byte order, which is incompatible with Parquet/PyArrow. All column arrays needed to be converted to native byte order:

```python
if col_data.dtype.byteorder not in ("=", "|", "<"):
    col_data = col_data.astype(col_data.dtype.newbyteorder("="))
```

---

## 4. Pipeline Steps

The complete pipeline is implemented in `cross_match_subaru_cosmos.py` and consists of the following steps:

### Step 1: Initialize Dask Client

```python
from dask.distributed import Client
client = Client()
```

Dask enables parallel/distributed processing of large datasets.

### Step 2: Convert Subaru CSV to HATS Format

```python
from hats_import.catalog.file_readers import CsvReader
from hats_import.pipeline import ImportArguments, pipeline_with_client

subaru_args = ImportArguments(
    sort_columns="object_id",
    ra_column="ra",
    dec_column="dec",
    input_file_list=["catalogs/928587.csv"],  # header-fixed copy
    file_reader=CsvReader(chunksize=250_000, usecols=SUBARU_COLUMNS),
    output_artifact_name="subaru_hsc",
    output_path="catalogs",
)
pipeline_with_client(subaru_args, client)
```

The HATS import pipeline:
1. **Plans** the HEALPix partitioning scheme
2. **Maps** each source to a HEALPix pixel based on RA/Dec
3. **Bins** sources into their assigned pixels
4. **Splits** data into per-pixel Parquet files
5. **Reduces** and writes the final catalog structure

### Step 3: Convert COSMOS FITS to HATS Format

First, pre-convert FITS to slim Parquet (45 columns, 227 MB):

```python
from astropy.io import fits
# Read selected columns with memmap, convert byte order, save as Parquet
```

Then import the Parquet:

```python
cosmos_args = ImportArguments(
    sort_columns="id",
    ra_column="ra",
    dec_column="dec",
    input_file_list=["catalogs/COSMOSWeb_..._slim.parquet"],
    file_reader="parquet",
    output_artifact_name="cosmos_web",
    output_path="catalogs",
)
pipeline_with_client(cosmos_args, client)
```

### Step 4: Generate Margin Cache

A **margin cache** duplicates objects near HEALPix tile boundaries so that cross-matches at the edges are not missed. Without it, objects that fall exactly on a tile boundary could miss their true nearest neighbor in the adjacent tile.

```python
from hats_import.margin_cache.margin_cache_arguments import MarginCacheArguments

margin_args = MarginCacheArguments(
    input_catalog_path="catalogs/cosmos_web",
    output_path="catalogs",
    output_artifact_name="cosmos_web_margin",
    margin_threshold=1.0,  # arcseconds, must be >= search radius
)
pipeline_with_client(margin_args, client)
```

### Step 5: Load Catalogs with LSDB

```python
import lsdb

subaru_cat = lsdb.read_hats("catalogs/subaru_hsc")
cosmos_cat = lsdb.read_hats("catalogs/cosmos_web", margin_cache="catalogs/cosmos_web_margin")
```

### Step 6: Cross-Match

```python
xmatch = subaru_cat.crossmatch(
    cosmos_cat,
    n_neighbors=1,
    radius_arcsec=1.0,
    how="inner",
    suffixes=("_subaru", "_cosmos"),
    suffix_method="overlapping_columns",
)
```

**Parameters:**

| Parameter | Value | Description |
|---|---|---|
| `n_neighbors` | 1 | Find the single closest match per object |
| `radius_arcsec` | 1.0 | Maximum match distance in arcseconds |
| `how` | `"inner"` | Only keep objects that have a match in both catalogs |
| `suffixes` | `("_subaru", "_cosmos")` | Suffixes for overlapping column names (ra, dec) |
| `suffix_method` | `"overlapping_columns"` | Only rename columns that exist in both catalogs |
| Algorithm | KdTreeCrossmatch (default) | KD-tree nearest-neighbor search |

### Step 7: Save Results

```python
# As HATS catalog (for efficient re-use with LSDB)
xmatch.write_catalog("catalogs/subaru_x_cosmos")

# As CSV (for general-purpose analysis)
result_df = xmatch.compute()
result_df.to_csv("catalogs/subaru_x_cosmos_result.csv")
```

---

## 5. Results Summary

| Metric | Value |
|---|---|
| **Subaru input objects** | 1,168,840 |
| **COSMOS input objects** | 784,016 |
| **Search radius** | 1.0 arcsec |
| **Matched objects** | 298,688 |
| **Match rate (Subaru)** | 25.6% |
| **Match rate (COSMOS)** | 38.1% |
| **Median separation** | 0.064 arcsec |
| **Output columns** | 78 (including `_dist_arcsec`) |

The match rate is limited by the footprint overlap: Subaru's circular field-of-view is significantly larger than the COSMOS rectangular footprint, so most unmatched Subaru objects simply fall outside the COSMOS coverage area.

---

## 6. Output Files

### Catalogs

| File/Directory | Size | Description |
|---|---|---|
| `catalogs/subaru_hsc/` | -- | Subaru catalog in HATS format (HEALPix-partitioned Parquet) |
| `catalogs/cosmos_web/` | -- | COSMOS catalog in HATS format |
| `catalogs/cosmos_web_margin/` | -- | COSMOS margin cache for boundary completeness |
| `catalogs/subaru_x_cosmos/` | -- | Cross-match result in HATS format |
| `catalogs/subaru_x_cosmos_result.csv` | 316 MB | Cross-match result as flat CSV |
| `catalogs/COSMOSWeb_..._slim.parquet` | 227 MB | Intermediate slim COSMOS Parquet (45 columns) |
| `catalogs/928587.csv` | 4.1 GB | Header-fixed copy of Subaru CSV |

### Columns in the Cross-Match Result

The output contains all selected columns from both catalogs, plus:

- `ra_subaru`, `dec_subaru` -- Subaru position (degrees)
- `ra_cosmos`, `dec_cosmos` -- COSMOS position (degrees)
- `_dist_arcsec` -- Angular separation between matched objects (arcseconds)

**Subaru columns (31):** `object_id`, `ra_subaru`, `dec_subaru`, `tract`, `patch`, `field`, `isprimary`, extinction corrections (`a_g` through `a_y`), CModel photometry for g/r/i/z/y bands (flux, mag, fluxerr, magerr).

**COSMOS columns (45):** `id`, `ra_cosmos`, `dec_cosmos`, `tile`, `mode`, `flag_star`, `flag_blend`, auto photometry for JWST bands (F115W, F150W, F277W, F444W, F770W, HST-F814W), SNR per band, morphology (`fwhm`, `a_image`, `b_image`, `kron_rad`), HSC model magnitudes for direct comparison with Subaru.

---

## 7. Diagnostic Plots

All plots are saved in the `plots/` directory.

### 7.1 Separation Histogram (`01_separation_histogram.png`)

![Separation Histogram](plots/01_separation_histogram.png)

Distribution of angular separations between matched pairs. The median separation is **0.064 arcsec**, indicating excellent astrometric agreement between the two catalogs. The distribution is strongly peaked at small separations, confirming that most matches are genuine associations rather than random coincidences.

### 7.2 Sky Distribution (`02_sky_distribution.png`)

![Sky Distribution](plots/02_sky_distribution.png)

RA/Dec scatter plot of all matched objects, color-coded by separation distance. The coverage traces the COSMOS field footprint. The grid pattern visible in the separations corresponds to the detector/tile boundaries in the Subaru data.

### 7.3 Astrometric Offsets (`03_astrometric_offsets.png`)

![Astrometric Offsets](plots/03_astrometric_offsets.png)

Left and center panels show the distributions of RA and Dec offsets (in arcseconds). Both are tightly centered on zero, confirming no systematic astrometric shift between catalogs. The right panel shows the 2D offset distribution with reference circles at 0.25, 0.5, and 1.0 arcsec -- the vast majority of matches fall well within 0.25 arcsec.

### 7.4 Magnitude Comparison -- i-band (`04_magnitude_comparison_i.png`)

![Magnitude Comparison](plots/04_magnitude_comparison_i.png)

Comparison of Subaru `i_cmodel_mag` vs COSMOS `mag_model_hsc-i` (both are HSC i-band measurements). Left panel shows the 1:1 correlation; right panel shows the residual with a median offset of **-0.061 mag**. The tight correlation validates the cross-match quality, as independently measured magnitudes for the same objects should agree.

### 7.5 Magnitude Distributions (`05_magnitude_distributions.png`)

![Magnitude Distributions](plots/05_magnitude_distributions.png)

Histograms of matched object magnitudes across all 5 Subaru bands (g, r, i, z, y) and the COSMOS F444W band. The distributions peak around mag 25-26, consistent with the expected depth of both surveys.

### 7.6 Separation vs Magnitude (`06_separation_vs_magnitude.png`)

![Separation vs Magnitude](plots/06_separation_vs_magnitude.png)

Scatter plot of match separation versus Subaru i-band magnitude. Fainter objects (higher magnitude) tend to have larger positional uncertainties, resulting in larger separations -- an expected trend.

### 7.7 Pixel Density Maps (`07_pixel_density_maps.png`)

![Pixel Density Maps](plots/07_pixel_density_maps.png)

Side-by-side 2D histograms (log scale) showing the spatial density of objects for:
- **Subaru HSC** (blue, 1,168,840 objects) -- circular field of view
- **COSMOS Web** (red, 784,016 objects) -- tilted rectangular footprint
- **Cross-match result** (purple, 298,688 matches) -- follows the overlap region

The cross-match density mirrors the COSMOS footprint within Subaru's wider coverage, confirming that the match rate is driven by the smaller COSMOS field.

### 7.8 Cross-Match Overlay (`08_crossmatch_overlay.png`)

![Cross-Match Overlay](plots/08_crossmatch_overlay.png)

All-sky overlay showing Subaru objects (gray), COSMOS objects (light blue), and matched objects (red). The red matched region precisely traces the COSMOS rectangular footprint within Subaru's larger circular coverage.

### 7.9 Zoomed Cross-Match Detail (`09_crossmatch_zoom.png`)

![Zoomed Detail](plots/09_crossmatch_zoom.png)

A 0.10 x 0.10 degree zoom into the field center, showing individual Subaru sources (blue dots) and COSMOS sources (red crosses). The dense overlap demonstrates the high source density in both catalogs and the effectiveness of the 1 arcsec matching radius.

---

## 8. Software and Dependencies

| Package | Purpose |
|---|---|
| `lsdb` | Loading HATS catalogs and performing the cross-match |
| `hats-import` | Converting CSV/FITS/Parquet to HATS format; margin cache generation |
| `hats` | HATS catalog I/O and inspection |
| `dask` | Distributed/parallel computation |
| `astropy` | FITS file reading |
| `matplotlib` | Plotting |
| `numpy` | Numerical operations |
| `pandas` | DataFrame operations |
| `pyarrow` | Parquet I/O |

Install all dependencies:

```bash
pip install lsdb hats-import matplotlib
```

---

## 9. How to Run

```bash
cd /Users/ymuza/practicas/doc/repos/cross_matching
python3 cross_match_subaru_cosmos.py
```

The script is **idempotent** -- intermediate results (HATS catalogs, margin cache, slim Parquet) are cached and reused on subsequent runs. To force a full re-run, set `OVERWRITE = True` at the top of the script.

### Configurable Parameters

Edit the top of `cross_match_subaru_cosmos.py`:

| Parameter | Default | Description |
|---|---|---|
| `SEARCH_RADIUS_ARCSEC` | `1.0` | Maximum match distance in arcseconds |
| `N_NEIGHBORS` | `1` | Number of nearest matches per object |
| `JOIN_TYPE` | `"inner"` | `"inner"` = only matched objects; `"left"` = keep all Subaru objects |
| `OVERWRITE` | `False` | Set `True` to regenerate all intermediate files |
| `SUBARU_COLUMNS` | 31 columns | Which Subaru columns to import (add more to include in the output) |
| `COSMOS_COLUMNS` | 45 columns | Which COSMOS columns to import |

---

## 10. Methodology Reference

This workflow follows the LSDB cross-matching methodology:

1. **Convert** source catalogs from their native format (CSV, FITS) into **HATS format** -- HEALPix-partitioned Parquet files that enable efficient spatial queries
2. **Generate margin caches** for the right catalog to ensure completeness at HEALPix tile boundaries
3. **Cross-match** using a KD-tree nearest-neighbor search within HEALPix pixel pairs
4. **Export** results as both a HATS catalog (for further LSDB analysis) and a flat CSV

Reference tutorial: [Cross-matching DES DR2 and Gaia DR3 with LSDB](https://docs.lsdb.io/en/latest/tutorials/pre_executed/des-gaia.html)

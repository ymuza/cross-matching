"""
Cross-matching Subaru HSC (CSV) and COSMOSWeb (FITS) catalogs using LSDB.

Based on the LSDB DES-Gaia cross-matching tutorial:
https://docs.lsdb.io/en/latest/tutorials/pre_executed/des-gaia.html

Both catalogs cover the COSMOS field and contain ra/dec columns in degrees.
- Subaru CSV:  ~1,168,840 rows, sort column: object_id
- COSMOS FITS: ~784,016 rows, sort column: id
"""

import shutil
from pathlib import Path

from dask.distributed import Client
from hats import read_hats
from hats.inspection import plot_pixels
from hats_import.catalog.file_readers import CsvReader
from hats_import.margin_cache.margin_cache_arguments import MarginCacheArguments
from hats_import.pipeline import ImportArguments, pipeline_with_client
import lsdb
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# 1. CONFIGURATION - adjust paths and parameters here
# ---------------------------------------------------------------------------

# Input catalog files
SUBARU_CSV = Path("/Users/ymuza/practicas/doc/928587.csv")
COSMOS_FITS = Path("/Users/ymuza/practicas/doc/COSMOSWeb_mastercatalog_v1_photom_primary.fits")

# Output directory for HATS-format catalogs
HATS_DIR = Path("/Users/ymuza/practicas/doc/repos/cross_matching/catalogs")

# Catalog names
SUBARU_HATS_NAME = "subaru_hsc"
COSMOS_HATS_NAME = "cosmos_web"
XMATCH_NAME = "subaru_x_cosmos"
COSMOS_MARGIN_NAME = "cosmos_web_margin"

# Derived paths
SUBARU_HATS_DIR = HATS_DIR / SUBARU_HATS_NAME
COSMOS_HATS_DIR = HATS_DIR / COSMOS_HATS_NAME
COSMOS_MARGIN_DIR = HATS_DIR / COSMOS_MARGIN_NAME
XMATCH_DIR = HATS_DIR / XMATCH_NAME

# Output plots directory
PLOTS_DIR = Path("/Users/ymuza/practicas/doc/repos/cross_matching/plots")

# Cross-match parameters
SEARCH_RADIUS_ARCSEC = 1.0   # maximum match distance in arcseconds
N_NEIGHBORS = 1               # number of nearest matches per object
JOIN_TYPE = "inner"            # "inner" = only matched objects, "left" = keep all from left catalog

# Set to True to overwrite existing HATS catalogs (useful for re-runs)
OVERWRITE = False

# Color scheme for star/galaxy classification plots
STAR_CLASS_COLORS = {
    "galaxy": "gray",
    "star": "red",
    "likely_galaxy": "orange",
    "likely_star": "royalblue",
    "unknown": "lightgray",
}

# Subaru CSV has 542 columns -- importing all of them causes OOM errors.
# Select only the columns needed for cross-matching and basic photometry.
# Add more column names here if you need additional data in the output.
SUBARU_COLUMNS = [
    "object_id", "ra", "dec",
    "tract", "patch", "field", "isprimary",
    # Extinction corrections
    "a_g", "a_r", "a_i", "a_z", "a_y",
    # CModel photometry (grizy bands)
    "g_cmodel_flux", "g_cmodel_mag", "g_cmodel_fluxerr", "g_cmodel_magerr",
    "r_cmodel_flux", "r_cmodel_mag", "r_cmodel_fluxerr", "r_cmodel_magerr",
    "i_cmodel_flux", "i_cmodel_mag", "i_cmodel_fluxerr", "i_cmodel_magerr",
    "z_cmodel_flux", "z_cmodel_mag", "z_cmodel_fluxerr", "z_cmodel_magerr",
    "y_cmodel_flux", "y_cmodel_mag", "y_cmodel_fluxerr", "y_cmodel_magerr",
    # Star/galaxy morphological classification (0=point source, 1=extended)
    "g_extendedness_value", "r_extendedness_value", "i_extendedness_value",
    "z_extendedness_value", "y_extendedness_value",
]

# COSMOS FITS has 287 columns, 2.2GB -- too large to load fully in memory.
# Select only essential columns for import. Add more if needed.
COSMOS_COLUMNS = [
    "id", "ra", "dec",
    "tile", "mode", "flag_star", "flag_star_hsc", "flag_blend",
    # JWST photometry (key bands)
    "mag_auto_f115w", "mag_auto_f150w", "mag_auto_f277w", "mag_auto_f444w", "mag_auto_f770w",
    "mag_auto_hst-f814w",
    "flux_auto_f115w", "flux_auto_f150w", "flux_auto_f277w", "flux_auto_f444w", "flux_auto_f770w",
    "flux_auto_hst-f814w",
    "flux_err_auto_f115w", "flux_err_auto_f150w", "flux_err_auto_f277w",
    "flux_err_auto_f444w", "flux_err_auto_f770w", "flux_err_auto_hst-f814w",
    "snr_f115w", "snr_f150w", "snr_f277w", "snr_f444w", "snr_f770w", "snr_hst-f814w",
    # Morphology
    "fwhm", "a_image", "b_image", "kron_rad",
    # Model photometry (HSC bands, for direct comparison with Subaru)
    "mag_model_hsc-g", "mag_model_hsc-r", "mag_model_hsc-i", "mag_model_hsc-z", "mag_model_hsc-y",
    "mag_err_model_hsc-g", "mag_err_model_hsc-r", "mag_err_model_hsc-i",
    "mag_err_model_hsc-z", "mag_err_model_hsc-y",
]

# ---------------------------------------------------------------------------
# 2. HELPER FUNCTIONS
# ---------------------------------------------------------------------------

def cleanup_if_overwrite(path: Path) -> None:
    """Remove existing HATS directory if OVERWRITE is enabled."""
    if OVERWRITE and path.exists():
        print(f"  Removing existing catalog at {path}")
        shutil.rmtree(path)


def slim_fits_to_parquet(fits_path: Path, output_dir: Path, columns: list[str]) -> Path:
    """Extract selected columns from a large FITS file and save as Parquet.

    This avoids loading the full 2.2GB FITS into the Dask worker memory.
    """
    parquet_path = output_dir / (fits_path.stem + "_slim.parquet")
    if parquet_path.exists():
        print(f"  Slim Parquet already exists at {parquet_path}")
        return parquet_path

    print(f"  Extracting {len(columns)} columns from FITS to Parquet...")
    from astropy.io import fits as astropy_fits
    import pandas as pd

    with astropy_fits.open(str(fits_path), memmap=True) as hdul:
        table = hdul[1]
        available = set(table.columns.names)
        use_cols = [c for c in columns if c in available]
        missing = [c for c in columns if c not in available]
        if missing:
            print(f"  Warning: columns not found in FITS (skipped): {missing}")

        data = {}
        for col in use_cols:
            col_data = table.data[col]
            # FITS columns can be multi-dimensional; only keep 1D
            if col_data.ndim == 1:
                # FITS uses big-endian byte order; convert to native for Parquet
                if col_data.dtype.byteorder not in ("=", "|", "<"):
                    col_data = col_data.astype(col_data.dtype.newbyteorder("="))
                data[col] = col_data
        df = pd.DataFrame(data)

    df.to_parquet(str(parquet_path), index=False)
    print(f"  Saved {len(df)} rows to {parquet_path}")
    return parquet_path


def fix_csv_header(input_csv: Path, output_dir: Path) -> Path:
    """Fix the Subaru CSV whose header starts with '# ' which confuses pandas.

    Creates a copy with the leading '# ' stripped from the first line.
    Only the header line is modified; data lines are copied as-is.
    """
    fixed_csv = output_dir / input_csv.name
    if fixed_csv.exists():
        return fixed_csv
    print(f"  Fixing CSV header (stripping leading '# ')...")
    with open(input_csv, "r") as fin, open(fixed_csv, "w") as fout:
        header = fin.readline()
        if header.startswith("# "):
            header = header[2:]
        elif header.startswith("#"):
            header = header[1:]
        fout.write(header)
        for line in fin:
            fout.write(line)
    print(f"  Fixed CSV saved to {fixed_csv}")
    return fixed_csv


def add_derived_columns(df):
    """Add color indices and a reconciled star/galaxy classification column.

    Color indices follow the convention bluer - redder (smaller wavelength
    minus larger wavelength), so that redder objects have larger color values.

    The ``star_class`` column reconciles HSC morphology (``i_extendedness_value``)
    with the COSMOS multi-band SED flag (``flag_star``) into a single label:
      - "star"   : both HSC and COSMOS agree the object is a star
      - "galaxy" : both agree it is a galaxy
      - "likely_galaxy" : HSC says point-source but COSMOS says galaxy
                          (compact galaxy misclassified by HSC morphology)
      - "likely_star"   : HSC says extended but COSMOS says star
      - "unknown"       : extendedness is NaN (no morphological measurement)
    """
    # -- Subaru optical color indices (CModel mags) -------------------------
    df["color_g_r"] = df["g_cmodel_mag"] - df["r_cmodel_mag"]
    df["color_r_i"] = df["r_cmodel_mag"] - df["i_cmodel_mag"]
    df["color_i_z"] = df["i_cmodel_mag"] - df["z_cmodel_mag"]
    df["color_z_y"] = df["z_cmodel_mag"] - df["y_cmodel_mag"]
    df["color_g_i"] = df["g_cmodel_mag"] - df["i_cmodel_mag"]
    df["color_r_z"] = df["r_cmodel_mag"] - df["z_cmodel_mag"]

    # -- Optical–infrared colors (Subaru CModel – COSMOS auto) --------------
    df["color_i_f115w"] = df["i_cmodel_mag"] - df["mag_auto_f115w"]
    df["color_i_f150w"] = df["i_cmodel_mag"] - df["mag_auto_f150w"]
    df["color_y_f277w"] = df["y_cmodel_mag"] - df["mag_auto_f277w"]
    df["color_y_f444w"] = df["y_cmodel_mag"] - df["mag_auto_f444w"]

    # -- JWST infrared color indices ----------------------------------------
    df["color_f115w_f150w"] = df["mag_auto_f115w"] - df["mag_auto_f150w"]
    df["color_f150w_f277w"] = df["mag_auto_f150w"] - df["mag_auto_f277w"]
    df["color_f277w_f444w"] = df["mag_auto_f277w"] - df["mag_auto_f444w"]

    # -- Reconciled star/galaxy classification ------------------------------
    ext = df.get("i_extendedness_value")
    fs = df.get("flag_star")

    if ext is not None and fs is not None:
        # Convert to numpy arrays, treating NaN as False for boolean operations
        ext_arr = np.asarray(ext)
        fs_arr = np.asarray(fs)
        ext_is_0 = np.array(ext_arr == 0, dtype=bool)
        ext_is_1 = np.array(ext_arr == 1, dtype=bool)
        fs_true = np.array(fs_arr == True, dtype=bool)
        fs_false = np.array(fs_arr == False, dtype=bool)
        conditions = [
            ext_is_0 & fs_true,
            ext_is_1 & fs_false,
            ext_is_0 & fs_false,
            ext_is_1 & fs_true,
        ]
        choices = ["star", "galaxy", "likely_galaxy", "likely_star"]
        df["star_class"] = np.select(conditions, choices, default="unknown")
        n = len(df)
        for label in choices + ["unknown"]:
            c = (df["star_class"] == label).sum()
            print(f"    star_class={label:15s}: {c:>8,d}  ({c/n*100:5.1f}%)")
    else:
        print("  Warning: extendedness or flag_star column missing, skipping star_class")

    return df


# ---------------------------------------------------------------------------
# 3. MAIN PIPELINE
# ---------------------------------------------------------------------------

def main():
    # Ensure output directory exists
    HATS_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 3a. Start Dask client for parallel processing
    # -----------------------------------------------------------------------
    print("Starting Dask client...")
    client = Client()
    print(f"  Dashboard: {client.dashboard_link}")

    # -----------------------------------------------------------------------
    # 3b. Convert Subaru CSV to HATS format
    # -----------------------------------------------------------------------
    # The Subaru CSV header starts with "# object_id,ra,dec,...".
    # The leading "# " must be stripped or pandas won't find the columns.
    # -----------------------------------------------------------------------
    if SUBARU_HATS_DIR.exists() and not OVERWRITE:
        print(f"Subaru HATS catalog already exists at {SUBARU_HATS_DIR}, skipping import.")
    else:
        cleanup_if_overwrite(SUBARU_HATS_DIR)
        print("Converting Subaru CSV to HATS format...")
        fixed_csv = fix_csv_header(SUBARU_CSV, HATS_DIR)
        subaru_args = ImportArguments(
            sort_columns="object_id",
            ra_column="ra",
            dec_column="dec",
            input_file_list=[str(fixed_csv)],
            file_reader=CsvReader(
                chunksize=250_000,
                usecols=SUBARU_COLUMNS,
            ),
            output_artifact_name=SUBARU_HATS_NAME,
            output_path=str(HATS_DIR),
        )
        pipeline_with_client(subaru_args, client)
        print("  Subaru import complete.")

    # -----------------------------------------------------------------------
    # 3c. Convert COSMOS FITS to HATS format
    # -----------------------------------------------------------------------
    if COSMOS_HATS_DIR.exists() and not OVERWRITE:
        print(f"COSMOS HATS catalog already exists at {COSMOS_HATS_DIR}, skipping import.")
    else:
        cleanup_if_overwrite(COSMOS_HATS_DIR)
        print("Converting COSMOS FITS to HATS format...")
        # Pre-convert the 2.2GB FITS to a slim Parquet with selected columns
        # to avoid blowing up Dask worker memory.
        cosmos_parquet = slim_fits_to_parquet(COSMOS_FITS, HATS_DIR, COSMOS_COLUMNS)
        cosmos_args = ImportArguments(
            sort_columns="id",
            ra_column="ra",
            dec_column="dec",
            input_file_list=[str(cosmos_parquet)],
            file_reader="parquet",
            output_artifact_name=COSMOS_HATS_NAME,
            output_path=str(HATS_DIR),
        )
        pipeline_with_client(cosmos_args, client)
        print("  COSMOS import complete.")

    # -----------------------------------------------------------------------
    # 3d. Generate margin cache for COSMOS (right catalog)
    # -----------------------------------------------------------------------
    # A margin cache duplicates objects near HEALPix tile boundaries so that
    # cross-matches at the edges are not missed. The margin_threshold should
    # be >= the search radius in arcseconds.
    # -----------------------------------------------------------------------
    if COSMOS_MARGIN_DIR.exists() and not OVERWRITE:
        print(f"COSMOS margin cache already exists at {COSMOS_MARGIN_DIR}, skipping.")
    else:
        cleanup_if_overwrite(COSMOS_MARGIN_DIR)
        print("Generating COSMOS margin cache...")
        margin_args = MarginCacheArguments(
            input_catalog_path=str(COSMOS_HATS_DIR),
            output_path=str(HATS_DIR),
            output_artifact_name=COSMOS_MARGIN_NAME,
            margin_threshold=SEARCH_RADIUS_ARCSEC,
        )
        pipeline_with_client(margin_args, client)
        print("  Margin cache complete.")

    # -----------------------------------------------------------------------
    # 3e. Load catalogs with LSDB
    # -----------------------------------------------------------------------
    print("\nLoading HATS catalogs with LSDB...")
    subaru_cat = lsdb.read_hats(str(SUBARU_HATS_DIR))
    cosmos_cat = lsdb.read_hats(str(COSMOS_HATS_DIR), margin_cache=str(COSMOS_MARGIN_DIR))

    print(f"  Subaru catalog loaded ({subaru_cat.hc_structure.catalog_info.total_rows} rows)")
    print(f"  COSMOS catalog loaded ({cosmos_cat.hc_structure.catalog_info.total_rows} rows)")

    # -----------------------------------------------------------------------
    # 3f. Perform the cross-match
    # -----------------------------------------------------------------------
    print(f"\nCross-matching catalogs (radius={SEARCH_RADIUS_ARCSEC} arcsec, "
          f"n_neighbors={N_NEIGHBORS}, join={JOIN_TYPE})...")

    xmatch = subaru_cat.crossmatch(
        cosmos_cat,
        n_neighbors=N_NEIGHBORS,
        radius_arcsec=SEARCH_RADIUS_ARCSEC,
        how=JOIN_TYPE,
        suffixes=("_subaru", "_cosmos"),
        suffix_method="overlapping_columns",
    )

    # -----------------------------------------------------------------------
    # 3g. Compute and save results
    # -----------------------------------------------------------------------
    # Save as HATS catalog
    if XMATCH_DIR.exists() and not OVERWRITE:
        print(f"Cross-match HATS output already exists at {XMATCH_DIR}, skipping save.")
    else:
        cleanup_if_overwrite(XMATCH_DIR)
        print("Saving cross-match result as HATS catalog...")
        try:
            xmatch.write_catalog(str(XMATCH_DIR))
        except (TypeError, AttributeError):
            xmatch.to_hats(str(XMATCH_DIR))
        print(f"  Saved to {XMATCH_DIR}")

    # Compute to pandas DataFrame
    print("Computing cross-match results to DataFrame...")
    result_df = xmatch.compute()

    # -----------------------------------------------------------------------
    # 3g-ii. Derived color indices and star/galaxy classification
    # -----------------------------------------------------------------------
    print("Computing derived columns...")
    result_df = add_derived_columns(result_df)

    csv_output = HATS_DIR / "subaru_x_cosmos_result.csv"
    result_df.to_csv(str(csv_output), index=True)
    print(f"  Results saved to {csv_output}")

    # -----------------------------------------------------------------------
    # 3h. Summary statistics
    # -----------------------------------------------------------------------
    n_matched = len(result_df)
    print("\n" + "=" * 60)
    print("CROSS-MATCH SUMMARY")
    print("=" * 60)
    print(f"  Subaru input objects:  ~1,168,840")
    print(f"  COSMOS input objects:  ~784,016")
    print(f"  Search radius:         {SEARCH_RADIUS_ARCSEC} arcsec")
    print(f"  Matched objects:       {n_matched}")
    if n_matched > 0:
        match_rate_subaru = n_matched / 1_168_840 * 100
        match_rate_cosmos = n_matched / 784_016 * 100
        print(f"  Match rate (Subaru):   {match_rate_subaru:.1f}%")
        print(f"  Match rate (COSMOS):   {match_rate_cosmos:.1f}%")
    print("=" * 60)

    # -----------------------------------------------------------------------
    # 3i. Diagnostic plots
    # -----------------------------------------------------------------------
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    print("\nGenerating diagnostic plots...")

    # Load full catalogs as DataFrames for the density/crossmatch overlay plots
    print("  Loading full Subaru catalog for plotting...")
    subaru_full_df = subaru_cat.compute()
    print("  Loading full COSMOS catalog for plotting...")
    cosmos_full_df = cosmos_cat.compute()

    generate_plots(result_df, subaru_full_df, cosmos_full_df)

    # Cleanup
    client.close()
    print("\nDone!")


# ---------------------------------------------------------------------------
# 4. DIAGNOSTIC PLOTS
# ---------------------------------------------------------------------------

def generate_plots(df, subaru_df, cosmos_df):
    """Generate diagnostic visualizations of the cross-match results."""

    # Check if star_class column exists for classification-based plots
    has_star_class = "star_class" in df.columns

    # --- Plot 1: Distribution of angular separations (histogram + CDF) ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    dist = df["_dist_arcsec"]

    # Left panel: histogram
    axes[0].hist(dist, bins=100, color="steelblue", edgecolor="white", linewidth=0.3)
    axes[0].set_xlabel("Angular separation (arcsec)")
    axes[0].set_ylabel("Number of matches")
    axes[0].set_title("Distribution of cross-match separations")
    axes[0].axvline(dist.median(), color="red", ls="--", label=f"median = {dist.median():.3f}\"")
    axes[0].legend()

    # Right panel: cumulative distribution function
    sorted_dist = np.sort(dist)
    cdf = np.arange(1, len(sorted_dist) + 1) / len(sorted_dist)
    axes[1].plot(sorted_dist, cdf, color="steelblue", lw=2)
    axes[1].set_xlabel("Angular separation (arcsec)")
    axes[1].set_ylabel("Cumulative fraction")
    axes[1].set_title("Cumulative distribution of separations")
    axes[1].grid(alpha=0.3)
    median_val = dist.median()
    p95_val = np.percentile(dist, 95)
    axes[1].axvline(median_val, color="red", ls="--", label=f"median = {median_val:.3f}\"")
    axes[1].axvline(p95_val, color="green", ls="--", label=f"95th %ile = {p95_val:.3f}\"")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR / "01_separation_histogram.png"), dpi=150)
    plt.close()
    print(f"  Saved 01_separation_histogram.png")

    # --- Plot 2: Sky distribution colored by star_class ---
    fig, ax = plt.subplots(figsize=(8, 8))

    if has_star_class:
        # Plot in order: galaxies first (background), then rare classes on top
        order = ["galaxy", "likely_galaxy", "likely_star", "star"]
        plot_params = {
            "galaxy": {"s": 0.1, "alpha": 0.1, "zorder": 1},
            "likely_galaxy": {"s": 0.5, "alpha": 0.5, "zorder": 2},
            "likely_star": {"s": 2, "alpha": 0.8, "zorder": 3},
            "star": {"s": 2, "alpha": 0.8, "zorder": 4},
        }

        for class_label in order:
            if class_label in STAR_CLASS_COLORS:
                mask = df["star_class"] == class_label
                count = mask.sum()
                if count > 0:
                    ax.scatter(
                        df.loc[mask, "ra_subaru"], df.loc[mask, "dec_subaru"],
                        color=STAR_CLASS_COLORS[class_label],
                        label=f"{class_label} ({count:,})",
                        **plot_params.get(class_label, {"s": 1, "alpha": 0.5, "zorder": 1})
                    )

        ax.set_title("Sky distribution of matched objects by classification")
        ax.legend(markerscale=10, loc="upper right")
    else:
        # Fallback: use separation coloring
        sc = ax.scatter(
            df["ra_subaru"], df["dec_subaru"],
            c=df["_dist_arcsec"], cmap="viridis", s=0.1, alpha=0.5,
        )
        plt.colorbar(sc, ax=ax, label="Separation (arcsec)")
        ax.set_title("Sky distribution of matched objects")

    ax.set_xlabel("RA (deg)")
    ax.set_ylabel("Dec (deg)")
    ax.invert_xaxis()
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR / "02_sky_distribution.png"), dpi=150)
    plt.close()
    print(f"  Saved 02_sky_distribution.png")

    # --- Plot 3: RA/Dec offsets (astrometric residuals) with annotations ---
    dra = (df["ra_subaru"] - df["ra_cosmos"]) * 3600.0 * np.cos(np.radians(df["dec_subaru"]))
    ddec = (df["dec_subaru"] - df["dec_cosmos"]) * 3600.0

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # RA offset histogram
    axes[0].hist(dra, bins=100, color="steelblue", edgecolor="white", linewidth=0.3)
    axes[0].set_xlabel("dRA*cos(Dec) (arcsec)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("RA offset distribution")
    axes[0].axvline(0, color="gray", ls=":")

    # Dec offset histogram
    axes[1].hist(ddec, bins=100, color="indianred", edgecolor="white", linewidth=0.3)
    axes[1].set_xlabel("dDec (arcsec)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Dec offset distribution")
    axes[1].axvline(0, color="gray", ls=":")

    # 2D offset scatter with annotations
    axes[2].scatter(dra, ddec, s=0.05, alpha=0.3, color="black")
    axes[2].set_xlabel("dRA*cos(Dec) (arcsec)")
    axes[2].set_ylabel("dDec (arcsec)")
    axes[2].set_title("Astrometric offsets")
    axes[2].set_aspect("equal")
    axes[2].axhline(0, color="gray", ls=":", lw=0.5)
    axes[2].axvline(0, color="gray", ls=":", lw=0.5)

    # Draw circles at 0.25, 0.5, 1.0 arcsec
    for r in [0.25, 0.5, 1.0]:
        circle = plt.Circle((0, 0), r, fill=False, color="red", ls="--", lw=0.5)
        axes[2].add_patch(circle)

    # Add text annotations
    median_dra = np.median(dra)
    median_ddec = np.median(ddec)
    dist_2d = np.sqrt(dra**2 + ddec**2)
    frac_inside_025 = (dist_2d < 0.25).sum() / len(dist_2d)

    annotation_text = (
        f"Median dRA: {median_dra:.4f}\"\n"
        f"Median dDec: {median_ddec:.4f}\"\n"
        f"Inside 0.25\": {frac_inside_025*100:.1f}%"
    )
    axes[2].text(
        0.05, 0.95, annotation_text,
        transform=axes[2].transAxes,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
        fontsize=9,
    )

    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR / "03_astrometric_offsets.png"), dpi=150)
    plt.close()
    print(f"  Saved 03_astrometric_offsets.png")

    # --- Plot 4: Magnitude comparison by star_class ---
    mag_subaru_col = "i_cmodel_mag"
    mag_cosmos_col = "mag_model_hsc-i"
    if mag_subaru_col in df.columns and mag_cosmos_col in df.columns:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        mag_s = df[mag_subaru_col]
        mag_c = df[mag_cosmos_col]
        valid = np.isfinite(mag_s) & np.isfinite(mag_c) & (mag_s > 10) & (mag_c > 10)

        if has_star_class:
            # Plot galaxies as background
            mask_gal = valid & (df["star_class"] == "galaxy")
            if mask_gal.sum() > 0:
                axes[0].scatter(
                    mag_s[mask_gal], mag_c[mask_gal],
                    s=0.1, alpha=0.1, color="gray", label="galaxy"
                )
                axes[1].scatter(
                    mag_s[mask_gal], mag_s[mask_gal] - mag_c[mask_gal],
                    s=0.1, alpha=0.1, color="gray"
                )

            # Overlay likely_galaxy
            mask_lg = valid & (df["star_class"] == "likely_galaxy")
            if mask_lg.sum() > 0:
                axes[0].scatter(
                    mag_s[mask_lg], mag_c[mask_lg],
                    s=0.5, alpha=0.3, color="orange", label="likely_galaxy"
                )
                axes[1].scatter(
                    mag_s[mask_lg], mag_s[mask_lg] - mag_c[mask_lg],
                    s=0.5, alpha=0.3, color="orange"
                )

            # Overlay stars
            mask_star = valid & (df["star_class"] == "star")
            if mask_star.sum() > 0:
                axes[0].scatter(
                    mag_s[mask_star], mag_c[mask_star],
                    s=2, alpha=0.6, color="red", label="star"
                )
                axes[1].scatter(
                    mag_s[mask_star], mag_s[mask_star] - mag_c[mask_star],
                    s=2, alpha=0.6, color="red"
                )
        else:
            # Fallback: all in black
            axes[0].scatter(mag_s[valid], mag_c[valid], s=0.1, alpha=0.3, color="black")
            axes[1].scatter(
                mag_s[valid], mag_s[valid] - mag_c[valid],
                s=0.1, alpha=0.3, color="black"
            )

        # 1-to-1 comparison
        ms, mc = mag_s[valid], mag_c[valid]
        lims = [min(ms.min(), mc.min()), max(ms.max(), mc.max())]
        axes[0].plot(lims, lims, "k--", lw=1, label="1:1 line", zorder=0)
        axes[0].set_xlabel("Subaru i_cmodel_mag")
        axes[0].set_ylabel("COSMOS mag_model_hsc-i")
        axes[0].set_title("Magnitude comparison (i-band)")
        axes[0].legend(markerscale=10)

        # Residual plot with median lines
        diff = ms - mc
        axes[1].axhline(0, color="black", ls="--", lw=1, zorder=0)

        if has_star_class:
            # Add horizontal lines showing median offset per class
            for class_label, color in [("galaxy", "gray"), ("likely_galaxy", "orange"), ("star", "red")]:
                mask_cls = valid & (df["star_class"] == class_label)
                if mask_cls.sum() > 10:
                    median_offset = (mag_s[mask_cls] - mag_c[mask_cls]).median()
                    axes[1].axhline(
                        median_offset, color=color, ls=":", lw=1.5,
                        label=f"{class_label} med={median_offset:.3f}"
                    )
        else:
            axes[1].axhline(
                diff.median(), color="blue", ls=":", lw=1,
                label=f"median offset = {diff.median():.3f}"
            )

        axes[1].set_xlabel("Subaru i_cmodel_mag")
        axes[1].set_ylabel("Subaru - COSMOS (mag)")
        axes[1].set_title("Magnitude residual (i-band)")
        axes[1].set_ylim(-2, 2)
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(str(PLOTS_DIR / "04_magnitude_comparison_i.png"), dpi=150)
        plt.close()
        print(f"  Saved 04_magnitude_comparison_i.png")

    # --- Plot 5: Magnitude distributions by star_class (overlaid histograms) ---
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    bands_subaru = [
        ("g_cmodel_mag", "g"), ("r_cmodel_mag", "r"), ("i_cmodel_mag", "i"),
        ("z_cmodel_mag", "z"), ("y_cmodel_mag", "y"),
    ]

    for idx, (col, band) in enumerate(bands_subaru):
        if col not in df.columns:
            continue
        ax = axes.flat[idx]
        ax_right = ax.twinx()  # secondary y-axis for rare classes

        vals = df[col]
        valid = np.isfinite(vals) & (vals > 10) & (vals < 35)

        if has_star_class:
            # Plot galaxies on left axis (dominant population)
            mask_gal = valid & (df["star_class"] == "galaxy")
            if mask_gal.sum() > 0:
                ax.hist(
                    vals[mask_gal], bins=80, histtype="stepfilled", alpha=0.4,
                    color="gray", label="galaxy"
                )

            # Plot rare classes on right axis
            rare_classes = ["likely_galaxy", "star", "likely_star"]
            for class_label in rare_classes:
                if class_label in STAR_CLASS_COLORS:
                    mask_cls = valid & (df["star_class"] == class_label)
                    if mask_cls.sum() > 0:
                        ax_right.hist(
                            vals[mask_cls], bins=80, histtype="stepfilled", alpha=0.4,
                            color=STAR_CLASS_COLORS[class_label], label=class_label
                        )

            ax.set_ylabel("Galaxy count")
            ax_right.set_ylabel("Star/rare count")

            # Legend only in first panel
            if idx == 0:
                lines1, labels1 = ax.get_legend_handles_labels()
                lines2, labels2 = ax_right.get_legend_handles_labels()
                ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
        else:
            # Fallback: single histogram
            ax.hist(vals[valid], bins=80, color="steelblue", edgecolor="white", linewidth=0.3)
            ax_right.set_yticks([])

        ax.set_xlabel(f"{band}-band mag")
        ax.set_title(f"Subaru {band}-band")

    # Use last panel for COSMOS F444W
    if "mag_auto_f444w" in df.columns:
        ax = axes.flat[5]
        vals = df["mag_auto_f444w"]
        valid = np.isfinite(vals) & (vals > 10) & (vals < 35)

        if has_star_class:
            ax_right = ax.twinx()
            mask_gal = valid & (df["star_class"] == "galaxy")
            if mask_gal.sum() > 0:
                ax.hist(
                    vals[mask_gal], bins=80, histtype="stepfilled", alpha=0.4,
                    color="gray"
                )
            rare_classes = ["likely_galaxy", "star", "likely_star"]
            for class_label in rare_classes:
                if class_label in STAR_CLASS_COLORS:
                    mask_cls = valid & (df["star_class"] == class_label)
                    if mask_cls.sum() > 0:
                        ax_right.hist(
                            vals[mask_cls], bins=80, histtype="stepfilled", alpha=0.4,
                            color=STAR_CLASS_COLORS[class_label]
                        )
            ax.set_ylabel("Galaxy count")
            ax_right.set_ylabel("Star/rare count")
        else:
            ax.hist(vals[valid], bins=80, color="indianred", edgecolor="white", linewidth=0.3)

        ax.set_xlabel("F444W mag")
        ax.set_title("COSMOS F444W")

    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR / "05_magnitude_distributions.png"), dpi=150)
    plt.close()
    print(f"  Saved 05_magnitude_distributions.png")

    # --- Plot 6: Separation vs magnitude with running medians ---
    if "i_cmodel_mag" in df.columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        mag = df["i_cmodel_mag"]
        dist_col = df["_dist_arcsec"]
        valid = np.isfinite(mag) & (mag > 10) & (mag < 35)

        if has_star_class:
            # Plot galaxies as background
            mask_gal = valid & (df["star_class"] == "galaxy")
            if mask_gal.sum() > 0:
                ax.scatter(
                    mag[mask_gal], dist_col[mask_gal],
                    s=0.1, alpha=0.1, color="gray", label="galaxy"
                )

            # Overlay likely_galaxy
            mask_lg = valid & (df["star_class"] == "likely_galaxy")
            if mask_lg.sum() > 0:
                ax.scatter(
                    mag[mask_lg], dist_col[mask_lg],
                    s=0.5, alpha=0.3, color="orange", label="likely_galaxy"
                )

            # Overlay stars
            mask_star = valid & (df["star_class"] == "star")
            if mask_star.sum() > 0:
                ax.scatter(
                    mag[mask_star], dist_col[mask_star],
                    s=2, alpha=0.5, color="red", label="star"
                )

            # Running medians for each class (0.5 mag bins)
            mag_bins = np.arange(10, 35, 0.5)
            for class_label, color, ls in [
                ("galaxy", "gray", "-"),
                ("likely_galaxy", "orange", "--"),
                ("star", "red", "-")
            ]:
                mask_cls = valid & (df["star_class"] == class_label)
                if mask_cls.sum() > 100:
                    bin_centers = []
                    bin_medians = []
                    for i in range(len(mag_bins) - 1):
                        in_bin = mask_cls & (mag >= mag_bins[i]) & (mag < mag_bins[i+1])
                        if in_bin.sum() > 10:
                            bin_centers.append((mag_bins[i] + mag_bins[i+1]) / 2)
                            bin_medians.append(np.nanmedian(dist_col[in_bin]))
                    if len(bin_centers) > 1:
                        ax.plot(
                            bin_centers, bin_medians, color=color, ls=ls, lw=2,
                            label=f"{class_label} median"
                        )
        else:
            # Fallback: all in black
            ax.scatter(mag[valid], dist_col[valid], s=0.1, alpha=0.2, color="black")

        ax.set_xlabel("Subaru i_cmodel_mag")
        ax.set_ylabel("Separation (arcsec)")
        ax.set_title("Match separation vs magnitude")
        ax.legend(markerscale=10)
        plt.tight_layout()
        plt.savefig(str(PLOTS_DIR / "06_separation_vs_magnitude.png"), dpi=150)
        plt.close()
        print(f"  Saved 06_separation_vs_magnitude.png")

    # --- Plot 7: Pixel density maps (2D histograms) ---
    # NO CHANGE - keep exactly as-is
    fig, axes = plt.subplots(1, 3, figsize=(21, 6))

    # Determine common RA/Dec range from all catalogs
    ra_min = min(subaru_df["ra"].min(), cosmos_df["ra"].min())
    ra_max = max(subaru_df["ra"].max(), cosmos_df["ra"].max())
    dec_min = min(subaru_df["dec"].min(), cosmos_df["dec"].min())
    dec_max = max(subaru_df["dec"].max(), cosmos_df["dec"].max())
    ra_range = [ra_min, ra_max]
    dec_range = [dec_min, dec_max]
    n_bins = 200

    from matplotlib.colors import LogNorm

    # Subaru density
    h0 = axes[0].hist2d(
        subaru_df["ra"], subaru_df["dec"], bins=n_bins,
        range=[ra_range, dec_range], cmap="Blues", norm=LogNorm(),
    )
    plt.colorbar(h0[3], ax=axes[0], label="Objects per pixel")
    axes[0].set_xlabel("RA (deg)")
    axes[0].set_ylabel("Dec (deg)")
    axes[0].set_title(f"Subaru HSC density ({len(subaru_df):,} objects)")
    axes[0].invert_xaxis()

    # COSMOS density
    h1 = axes[1].hist2d(
        cosmos_df["ra"], cosmos_df["dec"], bins=n_bins,
        range=[ra_range, dec_range], cmap="Reds", norm=LogNorm(),
    )
    plt.colorbar(h1[3], ax=axes[1], label="Objects per pixel")
    axes[1].set_xlabel("RA (deg)")
    axes[1].set_ylabel("Dec (deg)")
    axes[1].set_title(f"COSMOS Web density ({len(cosmos_df):,} objects)")
    axes[1].invert_xaxis()

    # Cross-match density
    h2 = axes[2].hist2d(
        df["ra_subaru"], df["dec_subaru"], bins=n_bins,
        range=[ra_range, dec_range], cmap="Purples", norm=LogNorm(),
    )
    plt.colorbar(h2[3], ax=axes[2], label="Matched per pixel")
    axes[2].set_xlabel("RA (deg)")
    axes[2].set_ylabel("Dec (deg)")
    axes[2].set_title(f"Cross-match density ({len(df):,} matches)")
    axes[2].invert_xaxis()

    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR / "07_pixel_density_maps.png"), dpi=150)
    plt.close()
    print(f"  Saved 07_pixel_density_maps.png")

    # --- Plot 8: Cross-match overlay (matched vs unmatched) ---
    fig, ax = plt.subplots(figsize=(10, 10))

    # Plot all Subaru objects in light blue (circular HSC FOV)
    ax.scatter(
        subaru_df["ra"], subaru_df["dec"],
        s=0.02, alpha=0.15, color="lightblue", label=f"Subaru unmatched",
        rasterized=True,
    )
    # Plot all COSMOS objects in light salmon/red (rectangular footprint)
    ax.scatter(
        cosmos_df["ra"], cosmos_df["dec"],
        s=0.02, alpha=0.15, color="lightsalmon", label=f"COSMOS unmatched",
        rasterized=True,
    )
    # Overlay matched objects in purple
    ax.scatter(
        df["ra_subaru"], df["dec_subaru"],
        s=0.05, alpha=0.3, color="purple", label=f"Matched ({len(df):,})",
        rasterized=True,
    )
    ax.set_xlabel("RA (deg)")
    ax.set_ylabel("Dec (deg)")
    ax.set_title("Cross-match overlay: Subaru (blue) + COSMOS (salmon) + Matched (purple)")
    ax.invert_xaxis()
    ax.legend(markerscale=50, loc="upper right")
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR / "08_crossmatch_overlay.png"), dpi=150)
    plt.close()
    print(f"  Saved 08_crossmatch_overlay.png")

    # --- Plot 9: Zoomed crossmatch detail (small region) ---
    # Zoom into a 0.1 x 0.1 deg region near the center of the field
    ra_center = (ra_min + ra_max) / 2
    dec_center = (dec_min + dec_max) / 2
    zoom = 0.05  # half-width in degrees

    fig, ax = plt.subplots(figsize=(10, 10))

    # Subaru unmatched in the zoom region (light gray circles)
    mask_s = (
        (subaru_df["ra"] > ra_center - zoom) & (subaru_df["ra"] < ra_center + zoom) &
        (subaru_df["dec"] > dec_center - zoom) & (subaru_df["dec"] < dec_center + zoom)
    )
    ax.scatter(
        subaru_df.loc[mask_s, "ra"], subaru_df.loc[mask_s, "dec"],
        s=4, alpha=0.5, color="lightgray", label="Subaru unmatched", marker="o",
    )

    # COSMOS unmatched in the zoom region (light gray crosses)
    mask_c = (
        (cosmos_df["ra"] > ra_center - zoom) & (cosmos_df["ra"] < ra_center + zoom) &
        (cosmos_df["dec"] > dec_center - zoom) & (cosmos_df["dec"] < dec_center + zoom)
    )
    ax.scatter(
        cosmos_df.loc[mask_c, "ra"], cosmos_df.loc[mask_c, "dec"],
        s=4, alpha=0.5, color="lightgray", label="COSMOS unmatched", marker="x",
    )

    # Matched objects colored by star_class at Subaru position
    mask_m = (
        (df["ra_subaru"] > ra_center - zoom) & (df["ra_subaru"] < ra_center + zoom) &
        (df["dec_subaru"] > dec_center - zoom) & (df["dec_subaru"] < dec_center + zoom)
    )
    matched_zoom = df[mask_m]

    if has_star_class and len(matched_zoom) > 0:
        # Plot by classification with distinct markers
        class_configs = {
            "galaxy": {"marker": "o", "s": 4, "label": "galaxy"},
            "likely_galaxy": {"marker": "o", "s": 6, "label": "likely_galaxy"},
            "star": {"marker": "*", "s": 15, "label": "star"},
            "likely_star": {"marker": "D", "s": 12, "label": "likely_star"},
        }

        for class_label, config in class_configs.items():
            mask_cls = matched_zoom["star_class"] == class_label
            count_cls = mask_cls.sum()
            if count_cls > 0:
                ax.scatter(
                    matched_zoom.loc[mask_cls, "ra_subaru"],
                    matched_zoom.loc[mask_cls, "dec_subaru"],
                    color=STAR_CLASS_COLORS[class_label],
                    marker=config["marker"],
                    s=config["s"],
                    alpha=0.8,
                    label=f"{config['label']} ({count_cls})",
                    zorder=5,
                )
    else:
        # Fallback: plot all matched in a single color
        if len(matched_zoom) > 0:
            ax.scatter(
                matched_zoom["ra_subaru"], matched_zoom["dec_subaru"],
                s=8, alpha=0.8, color="purple", label=f"Matched ({len(matched_zoom)})",
                marker="o", zorder=5,
            )

    ax.set_xlabel("RA (deg)")
    ax.set_ylabel("Dec (deg)")
    ax.set_title(f"Zoomed cross-match detail ({2*zoom:.2f} x {2*zoom:.2f} deg)")
    ax.invert_xaxis()
    ax.legend()
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR / "09_crossmatch_zoom.png"), dpi=150)
    plt.close()
    print(f"  Saved 09_crossmatch_zoom.png")

    print(f"\n  All plots saved to {PLOTS_DIR}/")


if __name__ == "__main__":
    main()

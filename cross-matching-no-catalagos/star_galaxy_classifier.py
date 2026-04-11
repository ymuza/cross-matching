"""
Random Forest star/galaxy classifier for HSC photometry.

Inspired by Gatto et al. (2026, arXiv:2603.25262v1), who showed that
multi-band photometric colors + photometric uncertainties outperform
morphology-based classification (extendedness) at faint magnitudes.

This script:
  1. Loads the cross-matched Subaru × COSMOSWeb catalog.
  2. Uses COSMOS ``flag_star`` as ground truth (reliable multi-band SED
     classification from JWST+HST data).
  3. Trains a Random Forest on Subaru color indices and magnitude errors.
  4. Evaluates performance vs. the HSC ``i_extendedness_value`` baseline.
  5. Applies the trained model to the full Subaru HSC catalog to predict
     star/galaxy for objects outside the COSMOS footprint.
  6. Saves the classified full catalog and diagnostic plots.
"""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

XMATCH_CSV = Path("catalogs/subaru_x_cosmos_result.csv")
SUBARU_CSV = Path("/Users/ymuza/practicas/doc/repos/cross_matching/catalogs/928587.csv")
OUTPUT_DIR = Path("catalogs")
PLOTS_DIR = Path("plots")
MODEL_PATH = OUTPUT_DIR / "star_galaxy_rf_model.pkl"

LEPHARE_FITS = Path("catalogs/COSMOSWeb_mastercatalog_v1_lephare.fits")
NIRCAM_PIXEL_SCALE = 0.03  # arcsec/pixel

STAR_CLASS_COLORS = {
    "galaxy": "gray",
    "star": "red",
    "likely_galaxy": "orange",
    "likely_star": "royalblue",
    "unknown": "lightgray",
}

# Subaru columns needed from the full catalog for prediction
SUBARU_PRED_COLUMNS = [
    "object_id", "ra", "dec",
    "g_cmodel_mag", "r_cmodel_mag", "i_cmodel_mag", "z_cmodel_mag", "y_cmodel_mag",
    "g_cmodel_magerr", "r_cmodel_magerr", "i_cmodel_magerr",
    "z_cmodel_magerr", "y_cmodel_magerr",
    "i_extendedness_value",
]

# Feature columns used by the classifier (colors + mag errors + extendedness)
# Following Gatto et al.: colors are the primary discriminant; mag errors act
# as a S/N proxy that improves performance at faint magnitudes.
COLOR_FEATURES = [
    "color_g_r", "color_r_i", "color_i_z", "color_z_y",
    "color_g_i", "color_r_z",
]
ERROR_FEATURES = [
    "g_cmodel_magerr", "r_cmodel_magerr", "i_cmodel_magerr",
    "z_cmodel_magerr", "y_cmodel_magerr",
]
MORPH_FEATURES = ["i_extendedness_value"]

FEATURE_COLS = COLOR_FEATURES + ERROR_FEATURES + MORPH_FEATURES

RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def compute_colors(df):
    """Add color index columns to a DataFrame with CModel magnitudes."""
    df["color_g_r"] = df["g_cmodel_mag"] - df["r_cmodel_mag"]
    df["color_r_i"] = df["r_cmodel_mag"] - df["i_cmodel_mag"]
    df["color_i_z"] = df["i_cmodel_mag"] - df["z_cmodel_mag"]
    df["color_z_y"] = df["z_cmodel_mag"] - df["y_cmodel_mag"]
    df["color_g_i"] = df["g_cmodel_mag"] - df["i_cmodel_mag"]
    df["color_r_z"] = df["r_cmodel_mag"] - df["z_cmodel_mag"]
    return df


def prepare_training_data(df):
    """Select rows with valid features and known labels from the cross-match."""
    df = compute_colors(df)
    label = df["flag_star"].astype(int)  # 1 = star, 0 = galaxy

    # Drop rows where any feature or label is NaN / infinite
    mask = np.ones(len(df), dtype=bool)
    for col in FEATURE_COLS:
        if col in df.columns:
            mask &= np.isfinite(df[col])
        else:
            mask = np.zeros(len(df), dtype=bool)
            break
    mask &= label.notna()

    X = df.loc[mask, FEATURE_COLS].values
    y = label[mask].values
    meta = df.loc[mask, ["i_cmodel_mag"]].copy()
    meta["index"] = np.where(mask)[0]
    return X, y, meta


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load cross-matched catalog
    # ------------------------------------------------------------------
    print("Loading cross-match catalog...")
    df = pd.read_csv(XMATCH_CSV)
    print(f"  {len(df)} rows loaded")

    # Load LePhare photo-z catalog and merge on COSMOS id.
    # LePhare FITS has no 'id' column -- it uses the same row order as the
    # photometry catalog.  We read the id from the slim parquet and attach it.
    COSMOS_PARQUET = Path("catalogs/COSMOSWeb_mastercatalog_v1_photom_primary_slim.parquet")
    if LEPHARE_FITS.exists() and COSMOS_PARQUET.exists():
        print("  Loading LePhare photo-z catalog...")
        from astropy.io import fits as astropy_fits
        with astropy_fits.open(str(LEPHARE_FITS), memmap=True) as hdul:
            lephare_table = hdul[1].data
            lephare_cols = ["zfinal", "type", "zpdf_med", "mass_med", "sfr_med"]
            lephare_data = {}
            for col in lephare_cols:
                col_data = lephare_table[col]
                if col_data.dtype.byteorder not in ("=", "|", "<"):
                    col_data = col_data.astype(col_data.dtype.newbyteorder("="))
                lephare_data[col] = col_data
        lephare_df = pd.DataFrame(lephare_data)
        # Attach COSMOS id from photometry parquet (same row order)
        cosmos_ids = pd.read_parquet(str(COSMOS_PARQUET), columns=["id"])
        lephare_df["id"] = cosmos_ids["id"].values
        df = df.merge(lephare_df, on="id", how="left")
        print(f"  LePhare merged: {df['zfinal'].notna().sum():,d} objects with photo-z")
    else:
        print("  Warning: LePhare FITS or COSMOS parquet not found, skipping photo-z merge")

    # If extendedness columns not yet in the CSV, merge them from Subaru
    if "i_extendedness_value" not in df.columns:
        print("  Merging extendedness columns from Subaru CSV...")
        subaru_ext = pd.read_csv(
            SUBARU_CSV,
            usecols=["object_id", "i_extendedness_value"],
        )
        df = df.merge(subaru_ext, on="object_id", how="left")

    # ------------------------------------------------------------------
    # 2. Prepare training data
    # ------------------------------------------------------------------
    print("Preparing training data...")
    X, y, meta = prepare_training_data(df)
    n_stars = y.sum()
    n_gals = len(y) - n_stars
    print(f"  Usable samples: {len(y):,d}  (stars: {n_stars:,d}, galaxies: {n_gals:,d})")

    X_train, X_test, y_train, y_test, meta_train, meta_test = train_test_split(
        X, y, meta, test_size=0.3, random_state=RANDOM_STATE, stratify=y,
    )
    print(f"  Train: {len(y_train):,d}   Test: {len(y_test):,d}")

    # ------------------------------------------------------------------
    # 3. Hyperparameter search (reduced grid for speed)
    # ------------------------------------------------------------------
    print("Running hyperparameter grid search...")
    param_grid = {
        "n_estimators": [200, 400],
        "max_depth": [15, 25, None],
        "min_samples_leaf": [1, 5],
        "max_features": ["sqrt", "log2"],
    }
    rf = RandomForestClassifier(
        random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1,
    )
    grid = GridSearchCV(
        rf, param_grid, cv=5, scoring="f1", n_jobs=-1, verbose=1,
    )
    grid.fit(X_train, y_train)
    best_rf = grid.best_estimator_
    print(f"  Best params: {grid.best_params_}")
    print(f"  Best CV F1:  {grid.best_score_:.4f}")

    # ------------------------------------------------------------------
    # 4. Evaluate on test set
    # ------------------------------------------------------------------
    y_pred = best_rf.predict(X_test)
    print("\n=== Random Forest — Test Set ===")
    print(classification_report(y_test, y_pred, target_names=["galaxy", "star"]))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion matrix (rows=true, cols=pred):")
    print(f"  galaxy→galaxy: {cm[0,0]:,d}   galaxy→star: {cm[0,1]:,d}")
    print(f"  star→galaxy:   {cm[1,0]:,d}   star→star:   {cm[1,1]:,d}")

    # Compare with extendedness baseline on the same test set
    ext_col_idx = FEATURE_COLS.index("i_extendedness_value")
    ext_pred = (X_test[:, ext_col_idx] == 0).astype(int)  # 0=point source → "star"
    print("\n=== Extendedness baseline — Test Set ===")
    print(classification_report(y_test, ext_pred, target_names=["galaxy", "star"]))

    # ------------------------------------------------------------------
    # 5. Feature importance
    # ------------------------------------------------------------------
    importances = best_rf.feature_importances_
    order = np.argsort(importances)[::-1]
    print("\nFeature importance:")
    for i in order:
        print(f"  {FEATURE_COLS[i]:25s}  {importances[i]:.4f}")

    # ------------------------------------------------------------------
    # 6. Diagnostic plots
    # ------------------------------------------------------------------
    print("\nGenerating diagnostic plots...")

    # 6a. Feature importance bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(
        [FEATURE_COLS[i] for i in order[::-1]],
        importances[order[::-1]],
        color="steelblue",
    )
    ax.set_xlabel("Feature importance")
    ax.set_title("Random Forest — Feature Importance")
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR / "10_rf_feature_importance.png"), dpi=150)
    plt.close()

    # 6b. Star contamination vs magnitude: RF vs extendedness
    mag_test = meta_test["i_cmodel_mag"].values
    mag_bins = np.arange(18, 28, 0.5)
    rf_contam = []      # fraction of predicted "stars" that are actually galaxies
    ext_contam = []
    rf_complete = []    # fraction of true stars recovered
    ext_complete = []
    bin_centers = []

    for i in range(len(mag_bins) - 1):
        mask = (mag_test >= mag_bins[i]) & (mag_test < mag_bins[i + 1])
        if mask.sum() < 10:
            continue
        bin_centers.append((mag_bins[i] + mag_bins[i + 1]) / 2)

        # RF
        rf_star_mask = mask & (y_pred == 1)
        rf_true_star_mask = mask & (y_test == 1)
        n_rf_star = rf_star_mask.sum()
        n_rf_contam = (rf_star_mask & (y_test == 0)).sum()
        rf_contam.append(n_rf_contam / max(n_rf_star, 1))
        rf_complete.append(
            (rf_star_mask & (y_test == 1)).sum() / max(rf_true_star_mask.sum(), 1)
        )

        # Extendedness
        ext_star_mask = mask & (ext_pred == 1)
        ext_true_star_mask = mask & (y_test == 1)
        n_ext_star = ext_star_mask.sum()
        n_ext_contam = (ext_star_mask & (y_test == 0)).sum()
        ext_contam.append(n_ext_contam / max(n_ext_star, 1))
        ext_complete.append(
            (ext_star_mask & (y_test == 1)).sum() / max(ext_true_star_mask.sum(), 1)
        )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(bin_centers, rf_contam, "o-", label="Random Forest", color="steelblue")
    axes[0].plot(bin_centers, ext_contam, "s--", label="Extendedness", color="indianred")
    axes[0].set_xlabel("i-band magnitude")
    axes[0].set_ylabel("Galaxy contamination in star sample")
    axes[0].set_title("Contamination: galaxies misclassified as stars")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(bin_centers, rf_complete, "o-", label="Random Forest", color="steelblue")
    axes[1].plot(bin_centers, ext_complete, "s--", label="Extendedness", color="indianred")
    axes[1].set_xlabel("i-band magnitude")
    axes[1].set_ylabel("Star completeness (recall)")
    axes[1].set_title("Completeness: fraction of true stars recovered")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR / "11_rf_vs_extendedness.png"), dpi=150)
    plt.close()

    # 6c. Color-color diagram colored by classification
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    gr_idx = FEATURE_COLS.index("color_g_r")
    ri_idx = FEATURE_COLS.index("color_r_i")
    iz_idx = FEATURE_COLS.index("color_i_z")

    for ax, xi, yi, xl, yl in [
        (axes[0], gr_idx, ri_idx, "g - r", "r - i"),
        (axes[1], ri_idx, iz_idx, "r - i", "i - z"),
    ]:
        # Plot galaxies first (background)
        gal_mask = y_test == 0
        ax.scatter(
            X_test[gal_mask, xi], X_test[gal_mask, yi],
            s=0.5, alpha=0.15, color="gray", label="Galaxy", rasterized=True,
        )
        # True stars
        star_mask = y_test == 1
        ax.scatter(
            X_test[star_mask, xi], X_test[star_mask, yi],
            s=8, alpha=0.7, color="red", label="Star (COSMOS)", zorder=5,
        )
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_xlim(-1, 3)
        ax.set_ylim(-1, 2)
        ax.legend(markerscale=3)
        ax.grid(alpha=0.3)

    axes[0].set_title("Color-color: g-r vs r-i")
    axes[1].set_title("Color-color: r-i vs i-z")
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR / "12_color_color_stars.png"), dpi=150)
    plt.close()

    # 6d. Plot 14 — Redshift distribution of misclassified galaxies
    if "zfinal" in df.columns:
        print("  Generating plot 14: redshift distribution of misclassified galaxies...")

        # Define populations from cross-match
        misclassified = (df["i_extendedness_value"] == 0) & (df["flag_star"] == False)
        confirmed_gal = (df["i_extendedness_value"] == 1) & (df["flag_star"] == False)

        # Filter to valid redshifts
        misclass_z = df.loc[misclassified & (df["zfinal"] > 0) & np.isfinite(df["zfinal"]), "zfinal"].values
        confirmed_z = df.loc[confirmed_gal & (df["zfinal"] > 0) & np.isfinite(df["zfinal"]), "zfinal"].values

        if len(misclass_z) > 0 and len(confirmed_z) > 0:
            fig, axes = plt.subplots(2, 2, figsize=(14, 11))

            # Top-left: Overlaid normalized histograms
            ax = axes[0, 0]
            ax.hist(confirmed_z, bins=80, range=[0, 7], density=True,
                   histtype='stepfilled', alpha=0.5, color='steelblue',
                   label=f'Confirmed galaxies (n={len(confirmed_z):,d})')
            ax.hist(misclass_z, bins=80, range=[0, 7], density=True,
                   histtype='stepfilled', alpha=0.5, color='red',
                   label=f'Misclassified as stars (n={len(misclass_z):,d})')
            ax.set_xlabel("Photometric redshift (zfinal)")
            ax.set_ylabel("Normalized density")
            ax.set_title("Photo-z Distribution")
            ax.legend()
            ax.grid(alpha=0.3)

            # Top-right: CDF
            ax = axes[0, 1]
            confirmed_z_sorted = np.sort(confirmed_z)
            misclass_z_sorted = np.sort(misclass_z)
            confirmed_cdf = np.arange(1, len(confirmed_z_sorted) + 1) / len(confirmed_z_sorted)
            misclass_cdf = np.arange(1, len(misclass_z_sorted) + 1) / len(misclass_z_sorted)

            ax.plot(confirmed_z_sorted, confirmed_cdf, color='steelblue',
                   label='Confirmed galaxies', linewidth=2)
            ax.plot(misclass_z_sorted, misclass_cdf, color='red',
                   label='Misclassified', linewidth=2)

            # Vertical lines at medians
            confirmed_median = np.median(confirmed_z)
            misclass_median = np.median(misclass_z)
            ax.axvline(confirmed_median, color='steelblue', linestyle='--', alpha=0.7,
                      label=f'Median: {confirmed_median:.2f}')
            ax.axvline(misclass_median, color='red', linestyle='--', alpha=0.7,
                      label=f'Median: {misclass_median:.2f}')

            ax.set_xlabel("Photometric redshift")
            ax.set_ylabel("Cumulative fraction")
            ax.set_title("Cumulative Distribution")
            ax.legend()
            ax.grid(alpha=0.3)

            # Bottom-left: Scatter z vs i-band magnitude
            ax = axes[1, 0]
            confirmed_mag = df.loc[confirmed_gal & (df["zfinal"] > 0) & np.isfinite(df["zfinal"]), "i_cmodel_mag"].values
            misclass_mag = df.loc[misclassified & (df["zfinal"] > 0) & np.isfinite(df["zfinal"]), "i_cmodel_mag"].values

            ax.scatter(confirmed_mag, confirmed_z, s=0.1, alpha=0.1, color='gray',
                      label='Confirmed galaxies', rasterized=True)
            ax.scatter(misclass_mag, misclass_z, s=0.5, alpha=0.3, color='red',
                      label='Misclassified', rasterized=True)
            ax.set_xlabel("i_cmodel_mag")
            ax.set_ylabel("Photometric redshift")
            ax.set_title("Redshift vs i-band Magnitude")
            ax.legend(markerscale=10)
            ax.grid(alpha=0.3)

            # Bottom-right: Summary statistics
            ax = axes[1, 1]
            total_misclass = misclassified.sum()
            total_with_z = len(misclass_z)
            frac_z1 = (misclass_z > 1).sum() / len(misclass_z) * 100
            frac_z2 = (misclass_z > 2).sum() / len(misclass_z) * 100
            frac_z4 = (misclass_z > 4).sum() / len(misclass_z) * 100

            stats_text = (
                f"Total misclassified (ext=0, flag_star=False): {total_misclass:,d}\n"
                f"With valid photo-z: {total_with_z:,d}\n\n"
                f"Redshift statistics:\n"
                f"  Misclassified median:  {misclass_median:.3f}\n"
                f"  Confirmed gal median:  {confirmed_median:.3f}\n\n"
                f"Misclassified galaxies at:\n"
                f"  z > 1: {frac_z1:.1f}%\n"
                f"  z > 2: {frac_z2:.1f}%\n"
                f"  z > 4: {frac_z4:.1f}%"
            )

            ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
                   verticalalignment='top', fontfamily='monospace', fontsize=10)
            ax.set_title("Summary Statistics")
            ax.axis('off')

            plt.tight_layout()
            plt.savefig(str(PLOTS_DIR / "14_misclassified_redshift_distribution.png"), dpi=150)
            plt.close()

    # 6e. Plot 15 — Angular size properties
    if all(col in df.columns for col in ["fwhm", "a_image", "b_image"]):
        print("  Generating plot 15: angular size properties...")

        # Define populations
        confirmed_gal = (df["i_extendedness_value"] == 1) & (df["flag_star"] == False)
        misclassified = (df["i_extendedness_value"] == 0) & (df["flag_star"] == False)
        true_stars = df["flag_star"] == True

        # Convert to arcseconds
        fwhm_arcsec_confirmed = df.loc[confirmed_gal, "fwhm"] * NIRCAM_PIXEL_SCALE
        fwhm_arcsec_misclass = df.loc[misclassified, "fwhm"] * NIRCAM_PIXEL_SCALE
        fwhm_arcsec_stars = df.loc[true_stars, "fwhm"] * NIRCAM_PIXEL_SCALE

        a_arcsec_confirmed = df.loc[confirmed_gal, "a_image"] * NIRCAM_PIXEL_SCALE
        a_arcsec_misclass = df.loc[misclassified, "a_image"] * NIRCAM_PIXEL_SCALE
        a_arcsec_stars = df.loc[true_stars, "a_image"] * NIRCAM_PIXEL_SCALE

        b_confirmed = df.loc[confirmed_gal, "b_image"]
        b_misclass = df.loc[misclassified, "b_image"]
        b_stars = df.loc[true_stars, "b_image"]

        a_confirmed = df.loc[confirmed_gal, "a_image"]
        a_misclass = df.loc[misclassified, "a_image"]
        a_stars = df.loc[true_stars, "a_image"]

        # Effective radius
        r_eff_confirmed = np.sqrt(a_confirmed * b_confirmed) * NIRCAM_PIXEL_SCALE
        r_eff_misclass = np.sqrt(a_misclass * b_misclass) * NIRCAM_PIXEL_SCALE
        r_eff_stars = np.sqrt(a_stars * b_stars) * NIRCAM_PIXEL_SCALE

        # Ellipticity
        ell_confirmed = 1 - b_confirmed / a_confirmed
        ell_misclass = 1 - b_misclass / a_misclass
        ell_stars = 1 - b_stars / a_stars

        fig, axes = plt.subplots(2, 2, figsize=(14, 11))

        # Top-left: FWHM distribution
        ax = axes[0, 0]
        ax.hist(fwhm_arcsec_confirmed[np.isfinite(fwhm_arcsec_confirmed)],
               bins=60, range=[0, 1.5], density=True, histtype='stepfilled',
               alpha=0.5, color='gold',
               label=f'Confirmed gal (median={np.nanmedian(fwhm_arcsec_confirmed):.3f}")')
        ax.hist(fwhm_arcsec_misclass[np.isfinite(fwhm_arcsec_misclass)],
               bins=60, range=[0, 1.5], density=True, histtype='stepfilled',
               alpha=0.5, color='red',
               label=f'Misclassified (median={np.nanmedian(fwhm_arcsec_misclass):.3f}")')
        ax.hist(fwhm_arcsec_stars[np.isfinite(fwhm_arcsec_stars)],
               bins=60, range=[0, 1.5], density=True, histtype='stepfilled',
               alpha=0.5, color='steelblue',
               label=f'True stars (median={np.nanmedian(fwhm_arcsec_stars):.3f}")')
        ax.set_xlabel("FWHM (arcsec)")
        ax.set_ylabel("Normalized density")
        ax.set_title("FWHM Distribution")
        ax.legend()
        ax.grid(alpha=0.3)

        # Top-right: Semi-major axis distribution
        ax = axes[0, 1]
        ax.hist(a_arcsec_confirmed[np.isfinite(a_arcsec_confirmed)],
               bins=60, range=[0, 1.5], density=True, histtype='stepfilled',
               alpha=0.5, color='gold',
               label=f'Confirmed gal (median={np.nanmedian(a_arcsec_confirmed):.3f}")')
        ax.hist(a_arcsec_misclass[np.isfinite(a_arcsec_misclass)],
               bins=60, range=[0, 1.5], density=True, histtype='stepfilled',
               alpha=0.5, color='red',
               label=f'Misclassified (median={np.nanmedian(a_arcsec_misclass):.3f}")')
        ax.hist(a_arcsec_stars[np.isfinite(a_arcsec_stars)],
               bins=60, range=[0, 1.5], density=True, histtype='stepfilled',
               alpha=0.5, color='steelblue',
               label=f'True stars (median={np.nanmedian(a_arcsec_stars):.3f}")')
        ax.set_xlabel("Semi-major axis (arcsec)")
        ax.set_ylabel("Normalized density")
        ax.set_title("Semi-major Axis Distribution")
        ax.legend()
        ax.grid(alpha=0.3)

        # Bottom-left: Effective radius vs magnitude
        ax = axes[1, 0]
        mag_confirmed = df.loc[confirmed_gal, "i_cmodel_mag"]
        mag_misclass = df.loc[misclassified, "i_cmodel_mag"]
        mag_stars = df.loc[true_stars, "i_cmodel_mag"]

        ax.scatter(mag_confirmed, r_eff_confirmed, s=0.1, alpha=0.1, color='gray',
                  label='Confirmed gal', rasterized=True)
        ax.scatter(mag_misclass, r_eff_misclass, s=0.5, alpha=0.3, color='red',
                  label='Misclassified', rasterized=True)
        ax.scatter(mag_stars, r_eff_stars, s=2, alpha=0.5, color='blue',
                  label='True stars', rasterized=True)
        ax.set_xlabel("i_cmodel_mag")
        ax.set_ylabel("Effective radius (arcsec)")
        ax.set_title("Size vs Magnitude")
        ax.legend(markerscale=10)
        ax.grid(alpha=0.3)

        # Bottom-right: Ellipticity distribution
        ax = axes[1, 1]
        ax.hist(ell_confirmed[np.isfinite(ell_confirmed)],
               bins=60, range=[0, 1], density=True, histtype='stepfilled',
               alpha=0.5, color='gold',
               label=f'Confirmed gal (median={np.nanmedian(ell_confirmed):.3f})')
        ax.hist(ell_misclass[np.isfinite(ell_misclass)],
               bins=60, range=[0, 1], density=True, histtype='stepfilled',
               alpha=0.5, color='red',
               label=f'Misclassified (median={np.nanmedian(ell_misclass):.3f})')
        ax.hist(ell_stars[np.isfinite(ell_stars)],
               bins=60, range=[0, 1], density=True, histtype='stepfilled',
               alpha=0.5, color='steelblue',
               label=f'True stars (median={np.nanmedian(ell_stars):.3f})')
        ax.set_xlabel("Ellipticity (1 - b/a)")
        ax.set_ylabel("Normalized density")
        ax.set_title("Ellipticity Distribution")
        ax.legend()
        ax.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(str(PLOTS_DIR / "15_misclassified_angular_size.png"), dpi=150)
        plt.close()

    print(f"  Saved plots 10-15 to {PLOTS_DIR}/")

    # ------------------------------------------------------------------
    # 7. Save the trained model
    # ------------------------------------------------------------------
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(best_rf, f)
    print(f"  Model saved to {MODEL_PATH}")

    # ------------------------------------------------------------------
    # 8. Apply to full Subaru catalog
    # ------------------------------------------------------------------
    print("\nClassifying full Subaru catalog...")
    print("  Loading full catalog (selected columns)...")
    subaru_full = pd.read_csv(SUBARU_CSV, usecols=SUBARU_PRED_COLUMNS)
    print(f"  {len(subaru_full):,d} objects loaded")

    subaru_full = compute_colors(subaru_full)

    # Build feature matrix — fill NaN extendedness with 0.5 (ambiguous)
    subaru_full["i_extendedness_value"] = (
        subaru_full["i_extendedness_value"].fillna(0.5)
    )
    feat_mask = np.ones(len(subaru_full), dtype=bool)
    for col in FEATURE_COLS:
        feat_mask &= np.isfinite(subaru_full[col])

    print(f"  Objects with valid features: {feat_mask.sum():,d} / {len(subaru_full):,d}")

    X_full = subaru_full.loc[feat_mask, FEATURE_COLS].values
    pred_full = best_rf.predict(X_full)
    prob_full = best_rf.predict_proba(X_full)[:, 1]  # P(star)

    subaru_full["rf_star_pred"] = np.nan
    subaru_full.loc[feat_mask, "rf_star_pred"] = pred_full
    subaru_full["rf_star_prob"] = np.nan
    subaru_full.loc[feat_mask, "rf_star_prob"] = prob_full

    n_pred_star = (pred_full == 1).sum()
    print(f"  Predicted stars: {n_pred_star:,d} ({n_pred_star/feat_mask.sum()*100:.2f}%)")
    print(f"  Predicted galaxies: {(pred_full == 0).sum():,d}")

    out_path = OUTPUT_DIR / "subaru_hsc_rf_classified.csv"
    subaru_full.to_csv(str(out_path), index=False)
    print(f"  Full classified catalog saved to {out_path}")

    # ------------------------------------------------------------------
    # 8b. Plot 13: HSC Point Sources Sky Distribution
    # ------------------------------------------------------------------
    if "i_extendedness_value" in subaru_full.columns:
        print("\nGenerating plot 13: HSC point sources sky distribution...")

        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        # Left panel: Scatter all objects
        ax = axes[0]
        galaxies = subaru_full["i_extendedness_value"] == 1
        point_sources = subaru_full["i_extendedness_value"] == 0

        n_gal = galaxies.sum()
        n_ps = point_sources.sum()

        # Plot galaxies first (background)
        ax.scatter(
            subaru_full.loc[galaxies, "ra"],
            subaru_full.loc[galaxies, "dec"],
            s=0.02, alpha=0.1, color="gray",
            label=f"Galaxies (ext=1, n={n_gal:,d})",
            rasterized=True
        )
        # Overlay point sources
        ax.scatter(
            subaru_full.loc[point_sources, "ra"],
            subaru_full.loc[point_sources, "dec"],
            s=0.5, alpha=0.5, color="red",
            label=f"Point sources (ext=0, n={n_ps:,d})",
            rasterized=True
        )
        ax.set_xlabel("RA (deg)")
        ax.set_ylabel("Dec (deg)")
        ax.invert_xaxis()
        ax.set_title("HSC Full Catalog: Stars (ext=0) over Galaxies (ext=1)")
        ax.legend(markerscale=10)
        ax.grid(alpha=0.3)

        # Right panel: 2D histogram of point sources only
        ax = axes[1]
        from matplotlib.colors import LogNorm

        ps_ra = subaru_full.loc[point_sources, "ra"].values
        ps_dec = subaru_full.loc[point_sources, "dec"].values

        h = ax.hist2d(ps_ra, ps_dec, bins=200, cmap="OrRd", norm=LogNorm(), rasterized=True)
        cbar = plt.colorbar(h[3], ax=ax)
        cbar.set_label("Point sources per pixel")
        ax.set_xlabel("RA (deg)")
        ax.set_ylabel("Dec (deg)")
        ax.invert_xaxis()
        ax.set_title("HSC Point Sources (ext=0) Density")
        ax.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(str(PLOTS_DIR / "13_hsc_point_sources_sky.png"), dpi=150)
        plt.close()

        print(f"  Saved plot 13 to {PLOTS_DIR}/")

    print("\nDone!")


if __name__ == "__main__":
    main()

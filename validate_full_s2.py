#!/usr/bin/env python3
"""
validate_full_s2.py

Comprehensive validation and quality audit script for Sentinel-2 full exports
against corresponding 10 m multi-band label chips in ./labels/<chip_id>.tif.

Reuses and extends the verified pilot validation logic:
1. Verifies dimensions (500 x 500 px).
2. Verifies 7 bands: B2, B3, B4, B8, B11, B12, n_obs.
3. Verifies UTM CRS, 10 m resolution, affine transform, and bounds alignment.
4. Audits uint16 radiometry and checks for unexpected all-zero reflectance pixels.
5. Audits n_obs statistics (mean, median, min, max, zero observation counts).
6. Generates checks/full_s2_export_validation_report.txt and checks/full_s2_export_validation.csv.
"""

import os
import sys
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

try:
    import rasterio
except ImportError:
    rasterio = None

BASE_DIR = Path("/Users/ashi/ResearchPaper/india_lulc")
CHIPS_FILE = BASE_DIR / "chips.csv"
LABELS_DIR = BASE_DIR / "labels"
CHECKS_DIR = BASE_DIR / "checks"
FULL_S2_DIR = BASE_DIR / "full_s2"
PILOT_S2_DIR = BASE_DIR / "pilot_s2"
MANIFEST_FILE = CHECKS_DIR / "full_s2_export_manifest.csv"
DEFAULT_REPORT_TXT = CHECKS_DIR / "full_s2_export_validation_report.txt"
DEFAULT_REPORT_CSV = CHECKS_DIR / "full_s2_export_validation.csv"
ALL_YEARS = list(range(2017, 2026))
EXPECTED_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12", "n_obs"]


def find_raster_file(chip_id, year, search_dirs):
    """
    Looks for the exported raster across candidate paths:
    1. full_s2/{year}/{chip_id}.tif
    2. full_s2/{year}/{chip_id}_{year}.tif
    3. pilot_s2/{chip_id}_{year}.tif
    """
    candidate_names = [
        f"{year}/{chip_id}.tif",
        f"{year}/{chip_id}_{year}.tif",
        f"{chip_id}_{year}.tif",
        f"{chip_id}.tif"
    ]
    for d in search_dirs:
        base = Path(d)
        for c in candidate_names:
            p = base / c
            if p.exists() and p.is_file():
                return p
    return None


def validate_single_raster(s2_path, label_path):
    """Performs full rasterio read-only validation of an exported raster against its label."""
    if rasterio is None:
        raise RuntimeError("rasterio is not installed.")

    res = {
        "s2_path": str(s2_path) if s2_path else None,
        "label_path": str(label_path),
        "opens_successfully": False,
        "label_opens_successfully": False,
        "width": None,
        "height": None,
        "dim_match": False,
        "crs": None,
        "label_crs": None,
        "crs_match": False,
        "res_x": None,
        "res_y": None,
        "res_10m": False,
        "transform_match": False,
        "bounds_match": False,
        "band_count": None,
        "band_count_match": False,
        "dtypes": None,
        "nodata": None,
        "pct_zero_obs": None,
        "n_obs_mean": None,
        "n_obs_median": None,
        "n_obs_min": None,
        "n_obs_max": None,
        "pct_all_zero_reflectance": None,
        "flag_dim_mismatch": False,
        "flag_crs_mismatch": False,
        "flag_transform_mismatch": False,
        "flag_band_count": False,
        "flag_high_zero_obs": False,
        "flag_all_zero_obs": False,
        "flag_unexpected_zero_refl": False,
        "overall_status": "FAILED"
    }

    if not s2_path or not os.path.exists(s2_path):
        res["overall_status"] = "MISSING_LOCAL"
        return res

    try:
        with rasterio.open(s2_path) as s2:
            res["opens_successfully"] = True
            res["width"] = s2.width
            res["height"] = s2.height
            res["crs"] = str(s2.crs)
            res["res_x"], res["res_y"] = s2.res
            res["band_count"] = s2.count
            res["dtypes"] = list(s2.dtypes)
            res["nodata"] = s2.nodata

            res["dim_match"] = (s2.width == 500 and s2.height == 500)
            res["res_10m"] = (abs(s2.res[0] - 10.0) < 1e-4 and abs(s2.res[1] - 10.0) < 1e-4)
            res["band_count_match"] = (s2.count == 7)

            if os.path.exists(label_path):
                with rasterio.open(label_path) as lbl:
                    res["label_opens_successfully"] = True
                    res["label_crs"] = str(lbl.crs)
                    res["crs_match"] = (s2.crs == lbl.crs)

                    t_s2 = s2.transform
                    t_lbl = lbl.transform
                    res["transform_match"] = (
                        abs(t_s2.a - t_lbl.a) < 1e-4 and
                        abs(t_s2.b - t_lbl.b) < 1e-4 and
                        abs(t_s2.c - t_lbl.c) < 1e-3 and
                        abs(t_s2.d - t_lbl.d) < 1e-4 and
                        abs(t_s2.e - t_lbl.e) < 1e-4 and
                        abs(t_s2.f - t_lbl.f) < 1e-3
                    )
                    b_s2 = s2.bounds
                    b_lbl = lbl.bounds
                    res["bounds_match"] = (
                        abs(b_s2.left - b_lbl.left) < 1e-3 and
                        abs(b_s2.bottom - b_lbl.bottom) < 1e-3 and
                        abs(b_s2.right - b_lbl.right) < 1e-3 and
                        abs(b_s2.top - b_lbl.top) < 1e-3
                    )

            if s2.count >= 7:
                n_obs_arr = s2.read(7)
                total_px = n_obs_arr.size
                zero_obs = np.sum(n_obs_arr == 0)
                res["pct_zero_obs"] = float((zero_obs / total_px) * 100.0)
                res["n_obs_mean"] = float(np.mean(n_obs_arr))
                res["n_obs_median"] = float(np.median(n_obs_arr))
                res["n_obs_min"] = int(np.min(n_obs_arr))
                res["n_obs_max"] = int(np.max(n_obs_arr))

                # Reflectance bands (1 to 6)
                refl = s2.read(list(range(1, 7)))
                all_zero_refl = np.all(refl == 0, axis=0)
                res["pct_all_zero_reflectance"] = float((np.sum(all_zero_refl) / total_px) * 100.0)

                # Quality flags
                res["flag_dim_mismatch"] = not (res["dim_match"])
                res["flag_crs_mismatch"] = not (res["crs_match"])
                res["flag_transform_mismatch"] = not (res["transform_match"])
                res["flag_band_count"] = not (res["band_count_match"])
                res["flag_high_zero_obs"] = bool(res["pct_zero_obs"] > 20.0)
                res["flag_all_zero_obs"] = bool(res["n_obs_max"] == 0)

                # Unexpected zero reflectance: all 6 bands zero while n_obs > 0
                unexpected_zero = np.sum(all_zero_refl & (n_obs_arr > 0))
                res["flag_unexpected_zero_refl"] = bool(unexpected_zero > 0)

                has_critical_failure = (
                    res["flag_dim_mismatch"] or
                    res["flag_crs_mismatch"] or
                    res["flag_transform_mismatch"] or
                    res["flag_band_count"] or
                    res["flag_all_zero_obs"] or
                    res["flag_unexpected_zero_refl"]
                )

                if has_critical_failure:
                    res["overall_status"] = "FAILED"
                elif res["flag_high_zero_obs"]:
                    res["overall_status"] = "FLAGGED_HIGH_CLOUDS"
                else:
                    res["overall_status"] = "PASSED"

    except Exception as e:
        res["error"] = str(e)
        res["overall_status"] = "ERROR"

    return res


def run_full_validation(chips_df, years, search_dirs, report_txt_path, report_csv_path):
    """Audits rasters for selected chips across target years and generates reports."""
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    print(f"\nStarting Sentinel-2 validation audit for {len(chips_df)} chips across {len(years)} years...")
    for _, r in chips_df.iterrows():
        cid = r["chip_id"]
        stratum = r["stratum"]
        split = r["split"]
        tile = r["tile"]
        epsg = int(r["epsg"])
        label_file = LABELS_DIR / f"{cid}.tif"

        for y in years:
            raster_path = find_raster_file(cid, y, search_dirs)
            val_res = validate_single_raster(raster_path, label_file)

            row = {
                "chip_id": cid,
                "stratum": stratum,
                "split": split,
                "tile": tile,
                "epsg": epsg,
                "year": y,
                "filename": raster_path.name if raster_path else f"{cid}_{y}.tif",
                "local_accessible": raster_path is not None,
                "raster_opens": val_res.get("opens_successfully"),
                "dim_500x500": val_res.get("dim_match"),
                "band_count_7": val_res.get("band_count_match"),
                "crs_matches_label": val_res.get("crs_match"),
                "res_10m": val_res.get("res_10m"),
                "transform_matches_label": val_res.get("transform_match"),
                "bounds_matches_label": val_res.get("bounds_match"),
                "dtype": val_res.get("dtypes")[0] if val_res.get("dtypes") else None,
                "nodata": val_res.get("nodata"),
                "pct_zero_obs": val_res.get("pct_zero_obs"),
                "n_obs_mean": val_res.get("n_obs_mean"),
                "n_obs_median": val_res.get("n_obs_median"),
                "n_obs_min": val_res.get("n_obs_min"),
                "n_obs_max": val_res.get("n_obs_max"),
                "pct_all_zero_reflectance": val_res.get("pct_all_zero_reflectance"),
                "flag_high_zero_obs": val_res.get("flag_high_zero_obs"),
                "flag_unexpected_zero_refl": val_res.get("flag_unexpected_zero_refl"),
                "overall_status": val_res.get("overall_status")
            }
            results.append(row)

    df_res = pd.DataFrame(results)
    df_res.to_csv(report_csv_path, index=False)
    print(f"✓ Saved machine-readable CSV report to: {report_csv_path}")

    # Generate executive text report
    total_evaluated = len(df_res)
    total_accessible = df_res["local_accessible"].sum()
    total_passed = (df_res["overall_status"] == "PASSED").sum()
    total_flagged = (df_res["overall_status"] == "FLAGGED_HIGH_CLOUDS").sum()
    total_failed = (df_res["overall_status"].isin(["FAILED", "ERROR"])).sum()
    total_missing = (df_res["overall_status"] == "MISSING_LOCAL").sum()

    lines = []
    lines.append("================================================================================")
    lines.append("SENTINEL-2 FULL EXPORT VALIDATION & QUALITY AUDIT REPORT")
    lines.append("Project: Nationwide India Urban-Change Sentinel-2 Export Validation")
    lines.append("Directory: /Users/ashi/ResearchPaper/india_lulc/")
    lines.append("================================================================================\n")
    lines.append("1. EXECUTIVE AUDIT SUMMARY")
    lines.append("-" * 80)
    lines.append(f"• Target Chip-Years Audited : {total_evaluated:,}")
    lines.append(f"• Local Rasters Found       : {total_accessible:,} / {total_evaluated:,}")
    lines.append(f"• Fully Passed (Clean)      : {total_passed:,} ({total_passed/max(total_accessible, 1)*100:.1f}% of found)")
    lines.append(f"• Flagged (>20% Clouds)     : {total_flagged:,}")
    lines.append(f"• Critical Failures/Errors  : {total_failed:,}")
    lines.append(f"• Missing Local Files       : {total_missing:,}\n")

    lines.append("2. RASTER METRICS AUDIT (MEASURED LOCAL FILES)")
    lines.append("-" * 80)
    lines.append(f"{'Filename':<25} | {'Dim':<7} | {'CRS':<6} | {'Res':<5} | {'Trn':<5} | {'n_obs Mean':<10} | {'% 0-obs':<7} | {'% 0-Refl':<8} | {'Status'}")
    lines.append("-" * 105)

    accessible_df = df_res[df_res["local_accessible"]].copy()
    for _, r in accessible_df.iterrows():
        fn = r["filename"]
        dim_str = "500x500" if r["dim_500x500"] else "MISMATCH"
        crs_str = "MATCH" if r["crs_matches_label"] else "DIFF"
        res_str = "10m" if r["res_10m"] else "DIFF"
        trn_str = "OK" if r["transform_matches_label"] else "ERR"
        n_obs_m = f"{r['n_obs_mean']:.1f}" if pd.notna(r['n_obs_mean']) else "N/A"
        z_obs = f"{r['pct_zero_obs']:.1f}%" if pd.notna(r['pct_zero_obs']) else "N/A"
        z_refl = f"{r['pct_all_zero_reflectance']:.1f}%" if pd.notna(r['pct_all_zero_reflectance']) else "N/A"
        stat = r["overall_status"]
        lines.append(f"{fn:<25} | {dim_str:<7} | {crs_str:<6} | {res_str:<5} | {trn_str:<5} | {n_obs_m:<10} | {z_obs:<7} | {z_refl:<8} | {stat}")

    lines.append("\n3. ARCHITECTURAL & GEODETIC INTEGRITY ASSESSMENT")
    lines.append("-" * 80)
    if total_accessible > 0:
        lines.append(f"✓ Grid Alignment: {(accessible_df['transform_matches_label'].sum() / total_accessible)*100:.1f}% of rasters perfectly match label grid affine transform.")
        lines.append(f"✓ CRS Consistency: {(accessible_df['crs_matches_label'].sum() / total_accessible)*100:.1f}% match native UTM zone CRS.")
        lines.append(f"✓ Resolution: {(accessible_df['res_10m'].sum() / total_accessible)*100:.1f}% verified exact 10.0 m.")
        lines.append(f"✓ Band Count: {(accessible_df['band_count_7'].sum() / total_accessible)*100:.1f}% verified exact 7 bands (B2, B3, B4, B8, B11, B12, n_obs).")
    else:
        lines.append("• No local rasters were found to audit.")

    lines.append("=" * 80 + "\n")

    report_text = "\n".join(lines)
    with open(report_txt_path, "w") as f:
        f.write(report_text)
    print(f"✓ Saved executive text report to: {report_txt_path}")
    print("\n" + report_text)
    return df_res


def main():
    parser = argparse.ArgumentParser(description="Sentinel-2 full export validation utility.")
    parser.add_argument("--chips", default=str(CHIPS_FILE), help="Path to chips.csv")
    parser.add_argument("--chip-ids", nargs="+", help="Specific chip IDs to validate")
    parser.add_argument("--pilot-5", action="store_true", help="Validate the 5 pilot chips")
    parser.add_argument("--years", nargs="+", type=int, default=ALL_YEARS, help="Years to validate")
    parser.add_argument("--data-dirs", nargs="+", default=[str(FULL_S2_DIR), str(PILOT_S2_DIR)], help="Local search directories")
    parser.add_argument("--report-txt", default=str(DEFAULT_REPORT_TXT), help="Path for output validation report")
    parser.add_argument("--report-csv", default=str(DEFAULT_REPORT_CSV), help="Path for output CSV metrics")

    args = parser.parse_args()

    df_chips = pd.read_csv(args.chips)
    if args.pilot_5:
        from export_chips_s2 import PILOT_5_CHIP_IDS
        df_chips = df_chips[df_chips["chip_id"].isin(PILOT_5_CHIP_IDS)].copy()
    elif args.chip_ids:
        df_chips = df_chips[df_chips["chip_id"].isin(args.chip_ids)].copy()

    run_full_validation(
        chips_df=df_chips,
        years=args.years,
        search_dirs=args.data_dirs,
        report_txt_path=Path(args.report_txt),
        report_csv_path=Path(args.report_csv)
    )


if __name__ == "__main__":
    main()


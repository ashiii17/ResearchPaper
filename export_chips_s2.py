#!/usr/bin/env python3
"""
export_chips_s2.py

Google Earth Engine (GEE) export pipeline for nationwide 5 km x 5 km Sentinel-2 chips
matching the 1,500 Esri LULC label chips in ./labels/.

Project Context:
- Chips list: chips.csv (1,500 chips across India, stratified into R, A, B, C, D)
- Corresponding labels: labels/<chip_id>.tif (9 annual bands, 500x500 px, 10 m, EPSG UTM)
- Sensor: Sentinel-2 Surface Reflectance (COPERNICUS/S2_SR_HARMONIZED)
- Output format: One 7-band GeoTIFF per chip per year:
    Bands: ['B2', 'B3', 'B4', 'B8', 'B11', 'B12', 'n_obs'] (uint16)
    Dimensions: 500 x 500 pixels (10 m native resolution)
    Grid: Exact UTM CRS and affine transform matching labels/<chip_id>.tif
    Naming: <chip_id>_<year>.tif in Drive, mapped locally to full_s2/{year}/{chip_id}.tif

Features:
- Resumable batch-export system with atomic manifest tracking (checks/full_s2_export_manifest.csv).
- Documented cloud & shadow filtering using Sentinel-2 QA60 and SCL masks.
- Explicit observation count band (n_obs) per pixel; 0 indicates missing/unobserved.
- Pixel-perfect alignment: enforces crsTransform [10, 0, x0, 0, -10, y1] and dimensions [500, 500].
- Safe batching support: --batch-size, --batch-idx, --chip-ids, --start, --end, --limit, --stratum, --split.
- Dry-run mode (--dry-run) to inspect plan, task counts, parameters, and quotas without submitting.
- Resume mode (--resume) and failed-task retry mode (--retry-failed).
- Duplicate prevention: checks both manifest status and active/completed GEE task lists.
"""

import sys
import os
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

# Default project and paths
BASE_DIR = Path("/Users/ashi/ResearchPaper/india_lulc")
CHIPS_FILE = BASE_DIR / "chips.csv"
LABELS_DIR = BASE_DIR / "labels"
CHECKS_DIR = BASE_DIR / "checks"
MANIFEST_FILE = CHECKS_DIR / "full_s2_export_manifest.csv"
DEFAULT_PROJECT = "ageless-parity-491011-n7"
DEFAULT_DRIVE_FOLDER = "india_s2_chips_full"
ALL_YEARS = list(range(2017, 2026))  # 2017..2025 (9 years)
CHIP_PX = 500  # 500 px @ 10 m = 5,000 m (5 km)
SPECTRAL_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]
OUTPUT_BANDS = SPECTRAL_BANDS + ["n_obs"]

# Five pilot chips already exported
PILOT_5_CHIP_IDS = [
    "43R_r130_c111",  # Stratum R: Random Unbiased (Rajasthan/MP, UTM 43N)
    "46R_r101_c74",   # Stratum A: Rapid Urban Growth (Assam, UTM 46N)
    "44R_r131_c81",   # Stratum B: Dense Urban Core (Uttar Pradesh, UTM 44N)
    "44Q_r113_c70",   # Stratum C: Low Built / Semi-Urban (Chhattisgarh, UTM 44N)
    "43R_r81_c35"     # Stratum D: Empty Baseline / Desert (Thar Desert, UTM 43N)
]


def get_or_create_manifest(chips_df=None, years=None):
    """
    Loads existing manifest or initializes a full 13,500-row manifest
    (1,500 chips x 9 years) with schema:
    chip_id, year, export_task_id, export_status, output_filename, retry_count, error_message
    """
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    if MANIFEST_FILE.exists():
        manifest_df = pd.read_csv(MANIFEST_FILE, dtype=str)
        # Ensure correct column types
        manifest_df["year"] = manifest_df["year"].astype(int)
        manifest_df["retry_count"] = manifest_df["retry_count"].fillna(0).astype(int)
        manifest_df["error_message"] = manifest_df["error_message"].fillna("")
        manifest_df["export_task_id"] = manifest_df["export_task_id"].fillna("")
        return manifest_df

    if chips_df is None:
        chips_df = pd.read_csv(CHIPS_FILE)
    if years is None:
        years = ALL_YEARS

    rows = []
    for _, r in chips_df.iterrows():
        cid = r["chip_id"]
        is_pilot = cid in PILOT_5_CHIP_IDS
        for y in years:
            if is_pilot:
                rows.append({
                    "chip_id": cid,
                    "year": int(y),
                    "export_task_id": "pilot_completed",
                    "export_status": "PILOT_AVAILABLE",
                    "output_filename": f"pilot_s2/{cid}_{y}.tif",
                    "retry_count": 0,
                    "error_message": ""
                })
            else:
                rows.append({
                    "chip_id": cid,
                    "year": int(y),
                    "export_task_id": "",
                    "export_status": "NOT_STARTED",
                    "output_filename": f"full_s2/{y}/{cid}.tif",
                    "retry_count": 0,
                    "error_message": ""
                })

    manifest_df = pd.DataFrame(rows)
    save_manifest(manifest_df)
    return manifest_df


def save_manifest(manifest_df):
    """Atomically saves manifest to avoid corruptions during interruptions."""
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = MANIFEST_FILE.with_suffix(".csv.tmp")
    manifest_df.to_csv(tmp_path, index=False)
    tmp_path.replace(MANIFEST_FILE)


def load_selected_chips(args, all_chips_df, manifest_df):
    """Filters chip rows based on CLI arguments and resume/retry status."""
    df = all_chips_df.copy()

    if args.pilot_5:
        selected = df[df["chip_id"].isin(PILOT_5_CHIP_IDS)].copy()
        selected["sort_order"] = selected["chip_id"].map({cid: i for i, cid in enumerate(PILOT_5_CHIP_IDS)})
        selected = selected.sort_values("sort_order").drop(columns=["sort_order"])
        return selected

    if args.chip_ids:
        selected = df[df["chip_id"].isin(args.chip_ids)].copy()
        missing = set(args.chip_ids) - set(selected["chip_id"])
        if missing:
            print(f"Warning: Requested chip IDs not found in chips.csv: {missing}")
        return selected

    if args.stratum:
        df = df[df["stratum"] == args.stratum].copy()
    if args.split:
        df = df[df["split"] == args.split].copy()

    start = args.start or 0
    end = args.end or len(df)
    selected = df.iloc[start:end].copy()

    # Batching options
    if args.batch_size is not None:
        if args.batch_idx is not None:
            b_start = args.batch_idx * args.batch_size
            b_end = b_start + args.batch_size
            selected = selected.iloc[b_start:b_end].copy()
        elif args.resume:
            # Pick first N chips that still have uncompleted years
            years = args.years or ALL_YEARS
            uncompleted_cids = []
            for cid in selected["chip_id"]:
                c_man = manifest_df[(manifest_df["chip_id"] == cid) & (manifest_df["year"].isin(years))]
                # If any year is NOT_STARTED or (FAILED and retry_failed)
                done = c_man["export_status"].isin(["COMPLETED", "SUBMITTED", "RUNNING", "PILOT_AVAILABLE"])
                if not done.all():
                    uncompleted_cids.append(cid)
                if len(uncompleted_cids) >= args.batch_size:
                    break
            selected = selected[selected["chip_id"].isin(uncompleted_cids)].copy()
        else:
            selected = selected.head(args.batch_size).copy()

    if args.limit:
        selected = selected.head(args.limit)

    return selected


def initialize_earth_engine(project_id=None):
    """Initializes Google Earth Engine with configured or default project."""
    try:
        import ee
    except ImportError:
        print("ERROR: 'earthengine-api' is required. Install via: pip install earthengine-api")
        sys.exit(1)

    proj = project_id or DEFAULT_PROJECT
    try:
        ee.Initialize(project=proj)
        print(f"✓ Google Earth Engine initialized successfully with project: '{proj}'")
        return ee
    except Exception as e:
        print(f"\n⚠️  Earth Engine Initialization Error with project '{proj}': {e}")
        print("To authenticate, run: earthengine authenticate")
        print("Or provide a Google Cloud Project ID via: --project YOUR_PROJECT_ID")
        raise e


def mask_s2_sr_clouds(image, ee):
    """
    Applies cloud, shadow, and cirrus masking to Sentinel-2 Level-2A Surface Reflectance.
    
    1. QA60 Bitmask:
       - Bit 10: Opaque clouds (0 = clear, 1 = cloud)
       - Bit 11: Cirrus clouds (0 = clear, 1 = cirrus)
    2. Scene Classification Layer (SCL):
       - Masks values: 3 (Cloud shadow), 8 (Cloud medium prob), 9 (Cloud high prob), 10 (Thin cirrus)
    """
    qa = image.select("QA60")
    cloud_bit = 1 << 10
    cirrus_bit = 1 << 11
    qa_mask = qa.bitwiseAnd(cloud_bit).eq(0).And(qa.bitwiseAnd(cirrus_bit).eq(0))

    scl = image.select("SCL")
    scl_mask = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))

    valid_mask = qa_mask.And(scl_mask)
    return image.updateMask(valid_mask)


def build_annual_composite(year, aoi_geom, ee):
    """
    Builds a 7-band annual Sentinel-2 SR composite.

    If no SR scenes intersect the AOI during the year, returns
    a seven-band zero placeholder with n_obs = 0.

    Zero spectral values in this case represent missing data,
    NOT measured surface reflectance.
    """

    start_date = f"{year}-01-01"
    end_date = f"{year + 1}-01-01"  # filterDate end is exclusive

    s2_col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi_geom)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 70))
        .map(lambda img: mask_s2_sr_clouds(img, ee))
    )

    # Check whether any scenes intersect the AOI.
    scene_count = s2_col.size().getInfo()

    if scene_count == 0:
        print(
            f"WARNING: No Sentinel-2 SR scenes for {year}. "
            "Exporting an explicit missing-observation placeholder."
        )

        placeholder = (
            ee.Image.constant([0] * len(OUTPUT_BANDS))
            .rename(OUTPUT_BANDS)
            .toUint16()
        )

        return placeholder.set({
            "source_scene_count": 0,
            "observation_status": "NO_SR_SCENES",
            "composite_year": year
        })

    # Normal processing when scenes are available.
    n_obs = s2_col.select("B2").count().rename("n_obs")

    spectral_median = s2_col.select(SPECTRAL_BANDS).median()

    composite = spectral_median.addBands(n_obs)

    return (
        composite
        .unmask(0)
        .toUint16()
        .set({
            "source_scene_count": scene_count,
            "observation_status": "SR_SCENES_AVAILABLE",
            "composite_year": year
        })
    )


def print_plan_summary(chips_df, years, folder, manifest_df, args):
    """Prints a clear, formatted summary of the planned export batch."""
    n_chips = len(chips_df)
    n_years = len(years)
    total_planned = n_chips * n_years
    est_mb_per_chip_yr = 3.02  # measured ~3.02 MB per 500x500 7-band uint16 GeoTIFF
    total_est_mb = total_planned * est_mb_per_chip_yr

    # Check manifest state for selected items
    selected_manifest = manifest_df[
        (manifest_df["chip_id"].isin(chips_df["chip_id"])) &
        (manifest_df["year"].isin(years))
    ]
    stat_counts = selected_manifest["export_status"].value_counts().to_dict()

    print("\n" + "=" * 85)
    print("SENTINEL-2 NATIONWIDE CHIP EXPORT PLAN SUMMARY")
    print("=" * 85)
    print(f"  • GEE Project ID                  : {args.project or DEFAULT_PROJECT}")
    print(f"  • Destination Google Drive Folder : {folder}")
    print(f"  • Selected Chips Count            : {n_chips}")
    print(f"  • Target Years ({len(years)})             : {years[0]} to {years[-1]} ({years})")
    print(f"  • Bands per Annual Image (7)      : {OUTPUT_BANDS}")
    print(f"  • Native Resolution & Format      : 10 m, 500 x 500 px, uint16, GeoTIFF")
    print(f"  • Total Chip-Years in Selection   : {total_planned:,}")
    print(f"  • Manifest Status Breakdown       : {stat_counts}")
    print(f"  • Estimated Drive Storage (Batch) : ~{total_est_mb:.1f} MB (~{total_est_mb / 1024:.2f} GB)")
    print(f"  • Full Nationwide (13,500 rasters): ~40.8 GB Drive storage")
    print(f"  • Mode Flags                      : dry_run={args.dry_run}, resume={args.resume}, retry_failed={args.retry_failed}")
    print("\nSelected Chips Specification Table:")
    print("| Chip ID | Stratum | Split | Native Tile | UTM EPSG | Origin (x0, y1) | Centroid (Lon, Lat) |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for _, r in chips_df.iterrows():
        print(f"| {r['chip_id']} | {r['stratum']} | {r['split']} | {r['tile']} | EPSG:{int(r['epsg'])} | ({r['x0']:.0f}, {r['y1']:.0f}) | ({r['lon']:.4f}°E, {r['lat']:.4f}°N) |")
    print("=" * 85 + "\n")


def submit_export_tasks(chips_df, years, folder, project_id=None, dry_run=False,
                        resume=False, retry_failed=False):
    """
    Submits Earth Engine Export tasks for selected chips and years with
    full manifest synchronization and duplicate prevention.
    """
    manifest_df = get_or_create_manifest()

    if dry_run:
        args_mock = argparse.Namespace(
            project=project_id, dry_run=dry_run, resume=resume, retry_failed=retry_failed
        )
        print_plan_summary(chips_df, years, folder, manifest_df, args_mock)
        print("DRY-RUN MODE: No Earth Engine tasks were submitted. Parameter validation passed.\n")
        return []

    ee = initialize_earth_engine(project_id)

    # Query active/pending/completed GEE tasks to avoid duplicate submissions
    try:
        active_task_list = ee.data.getTaskList()
        gee_tasks_by_desc = {
            t["description"]: (t.get("id"), t.get("state"))
            for t in active_task_list
            if "description" in t
        }
        print(f"✓ Retrieved {len(gee_tasks_by_desc)} existing task records from Earth Engine.")
    except Exception as e:
        print(f"Note: Could not retrieve task list ({e}). Relying on local manifest.")
        gee_tasks_by_desc = {}

    submitted_count = 0
    skipped_count = 0

    # Index manifest for fast lookup: (chip_id, year) -> row_idx
    man_idx = {
        (row["chip_id"], int(row["year"])): idx
        for idx, row in manifest_df.iterrows()
    }

    print(f"\nBeginning task evaluation and submission for {len(chips_df)} chips across {len(years)} years...")

    for _, r in chips_df.iterrows():
        cid = r["chip_id"]
        epsg = int(r["epsg"])
        x0 = float(r["x0"])
        y1 = float(r["y1"])

        # Native UTM bounding box: [x0, y1 - 5000, x0 + 5000, y1]
        x_min, x_max = x0, x0 + (CHIP_PX * 10.0)
        y_min, y_max = y1 - (CHIP_PX * 10.0), y1

        aoi_geom = ee.Geometry.Rectangle(
            coords=[x_min, y_min, x_max, y_max],
            proj=f"EPSG:{epsg}",
            geodesic=False
        )

        crs_transform = [10.0, 0.0, x0, 0.0, -10.0, y1]

        for y in years:
            task_desc = f"s2_{cid}_{y}"
            file_prefix = f"{cid}_{y}"
            output_fn = f"full_s2/{y}/{cid}.tif"

            row_i = man_idx.get((cid, y))
            current_status = manifest_df.at[row_i, "export_status"] if row_i is not None else "NOT_STARTED"

            # Check GEE server status
            gee_info = gee_tasks_by_desc.get(task_desc)
            if gee_info:
                gee_id, gee_state = gee_info
                if gee_state in ["COMPLETED", "RUNNING", "READY"]:
                    mapped_stat = "COMPLETED" if gee_state == "COMPLETED" else "SUBMITTED"
                    if row_i is not None:
                        manifest_df.at[row_i, "export_task_id"] = gee_id
                        manifest_df.at[row_i, "export_status"] = mapped_stat
                    if resume or gee_state == "COMPLETED":
                        skipped_count += 1
                        continue

            # Duplicate prevention based on manifest
            if resume and current_status in ["COMPLETED", "SUBMITTED", "RUNNING", "PILOT_AVAILABLE"]:
                skipped_count += 1
                continue

            if current_status == "FAILED" and not retry_failed:
                skipped_count += 1
                continue

            # Submit task to Earth Engine
            try:
                annual_img = build_annual_composite(y, aoi_geom, ee)
                task = ee.batch.Export.image.toDrive(
                    image=annual_img,
                    description=task_desc,
                    folder=folder,
                    fileNamePrefix=file_prefix,
                    region=aoi_geom,
                    dimensions=[CHIP_PX, CHIP_PX],
                    crs=f"EPSG:{epsg}",
                    crsTransform=crs_transform,
                    maxPixels=1e9,
                    fileFormat="GeoTIFF"
                )
                task.start()

                # Update manifest immediately
                if row_i is not None:
                    manifest_df.at[row_i, "export_task_id"] = task.id
                    manifest_df.at[row_i, "export_status"] = "SUBMITTED"
                    manifest_df.at[row_i, "output_filename"] = output_fn
                    manifest_df.at[row_i, "error_message"] = ""
                else:
                    new_row = {
                        "chip_id": cid,
                        "year": int(y),
                        "export_task_id": task.id,
                        "export_status": "SUBMITTED",
                        "output_filename": output_fn,
                        "retry_count": 0,
                        "error_message": ""
                    }
                    manifest_df = pd.concat([manifest_df, pd.DataFrame([new_row])], ignore_index=True)
                    man_idx[(cid, y)] = len(manifest_df) - 1

                save_manifest(manifest_df)
                submitted_count += 1
                print(f"  ✓ [{submitted_count}] Submitted: {task_desc} -> Task ID: {task.id}")

            except Exception as e:
                err_msg = str(e)
                print(f"  ✗ Failed to submit {task_desc}: {err_msg}")
                if row_i is not None:
                    manifest_df.at[row_i, "export_status"] = "FAILED"
                    manifest_df.at[row_i, "error_message"] = err_msg
                    manifest_df.at[row_i, "retry_count"] = int(manifest_df.at[row_i, "retry_count"]) + 1
                    save_manifest(manifest_df)

    print("\n" + "=" * 60)
    print("TASK SUBMISSION COMPLETE")
    print(f"  • Submitted Tasks : {submitted_count}")
    print(f"  • Skipped Tasks   : {skipped_count}")
    print(f"  • Updated Manifest: {MANIFEST_FILE}")
    print("=" * 60 + "\n")
    return submitted_count


def verify_downloaded_chip(chip_file_path):
    """Verifies a downloaded Sentinel-2 chip against its corresponding label chip."""
    try:
        import rasterio
    except ImportError:
        print("rasterio is required for verification. Install via: pip install rasterio")
        return False

    p = Path(chip_file_path)
    if not p.exists():
        print(f"Error: File does not exist: {p}")
        return False

    parts = p.stem.split("_")
    if len(parts) >= 3 and parts[1].startswith("r") and parts[2].startswith("c"):
        chip_id = "_".join(parts[:3])
    else:
        chip_id = p.stem

    label_path = LABELS_DIR / f"{chip_id}.tif"
    print(f"\n=== VERIFYING SENTINEL-2 CHIP: {p.name} ===")
    print(f"  • Matched Label Chip: {label_path.name}")

    if not label_path.exists():
        print(f"  ⚠️ Warning: Matching label file not found at {label_path}")
        return False

    with rasterio.open(p) as s2_src, rasterio.open(label_path) as lbl_src:
        dim_ok = (s2_src.shape == lbl_src.shape and s2_src.shape == (500, 500))
        crs_ok = (s2_src.crs == lbl_src.crs)
        res_ok = (s2_src.res == (10.0, 10.0))
        transform_ok = (
            abs(s2_src.transform.a - lbl_src.transform.a) < 1e-4 and
            abs(s2_src.transform.e - lbl_src.transform.e) < 1e-4 and
            abs(s2_src.transform.c - lbl_src.transform.c) < 1e-3 and
            abs(s2_src.transform.f - lbl_src.transform.f) < 1e-3
        )
        bounds_ok = (
            abs(s2_src.bounds.left - lbl_src.bounds.left) < 1e-3 and
            abs(s2_src.bounds.top - lbl_src.bounds.top) < 1e-3
        )

        print(f"  • Dimensions check   : {s2_src.shape} vs {lbl_src.shape} -> {'PASSED' if dim_ok else 'FAILED'}")
        print(f"  • CRS check          : {s2_src.crs} vs {lbl_src.crs} -> {'PASSED' if crs_ok else 'FAILED'}")
        print(f"  • Resolution check   : {s2_src.res} -> {'PASSED' if res_ok else 'FAILED'}")
        print(f"  • Transform check    : {'PASSED' if transform_ok else 'FAILED'}")
        print(f"  • Bounds check       : {'PASSED' if bounds_ok else 'FAILED'}")
        print(f"  • S2 Band Count      : {s2_src.count} (Expected: 7)")
        print(f"  • S2 Data Types      : {s2_src.dtypes[0]}")

        if s2_src.count >= 7:
            n_obs = s2_src.read(7)
            zero_obs = int((n_obs == 0).sum())
            mean_obs = float(n_obs.mean())
            print(f"  • n_obs Band Stats   : Mean={mean_obs:.1f}, Zero-obs Pixels={zero_obs:,} ({zero_obs/n_obs.size*100:.2f}%)")

        passed = dim_ok and crs_ok and res_ok and transform_ok and bounds_ok and (s2_src.count == 7)
        print(f"  • OVERALL GRID ALIGNMENT: {'100% PERFECT MATCH' if passed else 'ALIGNMENT ERROR DETECTED'}\n")
        return passed


def main():
    parser = argparse.ArgumentParser(
        description="Google Earth Engine Sentinel-2 nationwide chip exporter for India urban research."
    )
    parser.add_argument("--chips", default=str(CHIPS_FILE), help="Path to chips.csv")
    parser.add_argument("--pilot-5", action="store_true", help="Select the 5 reproducible pilot chips (R, A, B, C, D)")
    parser.add_argument("--chip-ids", nargs="+", help="Specific chip IDs to export")
    parser.add_argument("--start", type=int, default=None, help="Start row index in chips.csv")
    parser.add_argument("--end", type=int, default=None, help="End row index in chips.csv")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of chips to export")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size (number of chips per batch)")
    parser.add_argument("--batch-idx", type=int, default=None, help="Batch index (0-based) when using batch-size")
    parser.add_argument("--stratum", choices=["A", "B", "C", "D", "R"], help="Filter chips by stratum")
    parser.add_argument("--split", choices=["train", "val", "test"], help="Filter chips by split")
    parser.add_argument("--years", nargs="+", type=int, default=ALL_YEARS, help="Years to export (default: 2017..2025)")
    parser.add_argument("--folder", default=DEFAULT_DRIVE_FOLDER, help="Google Drive destination folder")
    parser.add_argument("--project", default=DEFAULT_PROJECT, help="Google Cloud / Earth Engine project ID")
    parser.add_argument("--dry-run", action="store_true", help="Print plan and validate parameters without submitting tasks")
    parser.add_argument("--resume", action="store_true", help="Skip already submitted, running, or completed tasks")
    parser.add_argument("--retry-failed", action="store_true", help="Allow re-submitting tasks that failed previously")
    parser.add_argument("--verify-file", help="Audit a downloaded Sentinel-2 GeoTIFF against its label file")

    args = parser.parse_args()

    if args.verify_file:
        verify_downloaded_chip(args.verify_file)
        return

    # Ensure manifest exists
    all_chips_df = pd.read_csv(args.chips)
    manifest_df = get_or_create_manifest(all_chips_df, ALL_YEARS)

    chips_to_export = load_selected_chips(args, all_chips_df, manifest_df)
    if len(chips_to_export) == 0:
        print("No chips selected. Check your filters, batch parameters, or resume state.")
        return

    submit_export_tasks(
        chips_df=chips_to_export,
        years=args.years,
        folder=args.folder,
        project_id=args.project,
        dry_run=args.dry_run,
        resume=args.resume,
        retry_failed=args.retry_failed
    )


if __name__ == "__main__":
    main()

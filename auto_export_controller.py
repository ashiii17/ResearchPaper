#!/usr/bin/env python3
"""
auto_export_controller.py

Autonomous, production-grade export controller and task orchestrator for the
nationwide Sentinel-2 export pipeline (1,500 chips across 2017–2025).

Core Responsibilities:
1. Single-Process Manifest Coordination:
   - Serves as the sole authoritative manager of checks/full_s2_export_manifest.csv.
   - Prevents file race conditions using a PID lockfile and process checks.
2. Queue & Quota-Aware Auto-Submission:
   - Submits configurable batches (default: 50 chips = 450 tasks) to Google Earth Engine.
   - Monitors active GEE tasks (READY and RUNNING).
   - Once the active queue drains below a threshold (default: 0 active tasks), automatically
     selects and submits the next batch of unstarted chips.
3. Multi-Layer Duplicate Prevention:
   - Verifies against both the local manifest status and live Earth Engine server task lists.
   - Never submits duplicate tasks.
4. Drive-Only Cloud Storage:
   - Exports directly to Google Drive ('india_s2_chips_full').
   - Performs zero local raster downloads, strictly preserving local disk space.
5. Failure & Retry Isolation:
   - Records task failure details in the manifest.
   - Avoids infinite resubmission loops for permanently failed chips.
6. Graceful Signal Handling:
   - Traps SIGINT (Ctrl+C) and SIGTERM.
   - Completes the current atomic disk write, cleans up lockfiles, and exits gracefully
     without cancelling already-running cloud tasks on Earth Engine.
7. Comprehensive Logging:
   - Outputs formatted console messages and writes structured timestamps to
     checks/auto_export_controller.log.
"""

import sys
import os
import time
import socket
import signal
import atexit
import logging
import argparse
import shutil
from pathlib import Path
import pandas as pd

# Set global default socket timeout (60s) to prevent indefinite HTTPS socket hangs
socket.setdefaulttimeout(60)

# Pipeline constants and defaults
BASE_DIR = Path("/Users/ashi/ResearchPaper/india_lulc")
CHIPS_FILE = BASE_DIR / "chips.csv"
CHECKS_DIR = BASE_DIR / "checks"
MANIFEST_FILE = CHECKS_DIR / "full_s2_export_manifest.csv"
LOCK_FILE = CHECKS_DIR / "auto_export_controller.pid"
LOG_FILE = CHECKS_DIR / "auto_export_controller.log"

DEFAULT_PROJECT = "ageless-parity-491011-n7"
DEFAULT_DRIVE_FOLDER = "india_s2_chips_full"
ALL_YEARS = list(range(2017, 2026))  # 2017..2025 (9 years)
CHIP_PX = 500  # 500 px @ 10 m = 5,000 m (5 km)
MIN_DISK_FREE_GB = 2.0
SPECTRAL_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]


# Global shutdown flag for graceful termination
shutdown_requested = False


def setup_logger():
    """Configures dual logging to console and persistent log file."""
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("auto_export_controller")
    logger.setLevel(logging.INFO)
    logger.handlers = []

    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File handler
    fh = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger


logger = setup_logger()


def signal_handler(signum, frame):
    """Handles SIGINT and SIGTERM gracefully."""
    global shutdown_requested
    signame = "SIGINT (Ctrl+C)" if signum == signal.SIGINT else "SIGTERM"
    logger.warning(f"Received {signame}. Requesting graceful shutdown...")
    shutdown_requested = True


signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


def acquire_process_lock():
    """
    Acquires PID lockfile to ensure only one coordinator process modifies
    the manifest and submits tasks.
    """
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    if LOCK_FILE.exists():
        try:
            with open(LOCK_FILE, "r") as f:
                old_pid = int(f.read().strip())
            # Check if process is still alive
            os.kill(old_pid, 0)
            logger.error(
                f"Another instance of auto_export_controller is already running (PID {old_pid}). "
                "Exiting to prevent concurrent manifest corruption."
            )
            sys.exit(1)
        except (ValueError, OSError):
            # Process is dead or lockfile corrupted; overwrite
            logger.warning(f"Removing stale lockfile from dead process.")
            LOCK_FILE.unlink(missing_ok=True)

    with open(LOCK_FILE, "w") as f:
        f.write(str(os.getpid()))

    def release_lock():
        if LOCK_FILE.exists():
            LOCK_FILE.unlink(missing_ok=True)

    atexit.register(release_lock)


def check_local_disk_space():
    """Returns free disk space in GB for the workspace directory."""
    stat = shutil.disk_usage(BASE_DIR)
    return stat.free / (1024 ** 3)


def perform_startup_checks():
    """Validates local environment, disk safety floor, and input files."""
    if not CHIPS_FILE.exists():
        logger.error(f"Chips file not found: {CHIPS_FILE}")
        sys.exit(1)

    if not MANIFEST_FILE.exists():
        logger.error(f"Manifest file not found: {MANIFEST_FILE}")
        sys.exit(1)

    free_gb = check_local_disk_space()
    logger.info(f"Workspace local free disk space: {free_gb:.2f} GB (Safety floor: {MIN_DISK_FREE_GB:.2f} GB)")
    if free_gb < MIN_DISK_FREE_GB:
        logger.error(f"Free disk space ({free_gb:.2f} GB) is below safety floor ({MIN_DISK_FREE_GB:.2f} GB). Aborting.")
        sys.exit(1)


def initialize_earth_engine(project_id=DEFAULT_PROJECT):
    """Initializes Google Earth Engine with configured project ID."""
    try:
        import ee
    except ImportError:
        logger.error("'earthengine-api' is required. Install via: pip install earthengine-api")
        sys.exit(1)

    try:
        ee.Initialize(project=project_id)
        logger.info(f"Earth Engine initialized successfully with project: '{project_id}'")
        return ee
    except Exception as e:
        logger.error(f"Failed to initialize Earth Engine with project '{project_id}': {e}")
        sys.exit(1)


def mask_s2_sr_clouds(image, ee):
    """Applies QA60 bitmask and SCL cloud/shadow filtering to Sentinel-2 Level-2A."""
    qa = image.select("QA60")
    cloud_bit = 1 << 10
    cirrus_bit = 1 << 11
    qa_mask = qa.bitwiseAnd(cloud_bit).eq(0).And(qa.bitwiseAnd(cirrus_bit).eq(0))

    scl = image.select("SCL")
    scl_mask = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))

    valid_mask = qa_mask.And(scl_mask)
    return image.updateMask(valid_mask)


def build_annual_composite(year, aoi_geom, ee):
    """Constructs 7-band annual composite (B2..B12, n_obs) cast to uint16."""
    start_date = f"{year}-01-01"
    end_date = f"{year}-12-31"

    s2_col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi_geom)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 70))
        .map(lambda img: mask_s2_sr_clouds(img, ee))
    )

    n_obs = s2_col.select("B2").count().rename("n_obs")
    spectral_median = s2_col.select(SPECTRAL_BANDS).median()
    composite = spectral_median.addBands(n_obs)
    return composite.unmask(0).toUint16()


def save_manifest_atomic(manifest_df):
    """Atomically writes manifest to avoid corruptions during interruptions."""
    tmp_path = MANIFEST_FILE.with_suffix(".csv.tmp")
    manifest_df.to_csv(tmp_path, index=False)
    tmp_path.replace(MANIFEST_FILE)


def sync_manifest_with_tasks(ee, manifest_df, save_to_disk=True):
    """
    Queries live Earth Engine task list (paginated) and synchronizes
    manifest statuses (COMPLETED, RUNNING, SUBMITTED, FAILED, CANCELLED).
    Returns (manifest_df, tasks_by_desc, sync_ok).
    """
    if not ee:
        return manifest_df, {}, False

    try:
        tasks = ee.data.getTaskList()
    except Exception as e:
        logger.warning(f"Could not retrieve Earth Engine task list ({e}). Using cached manifest.")
        return manifest_df, {}, False

    tasks_by_desc = {}
    tasks_by_id = {}
    for t in tasks:
        if "description" in t:
            tasks_by_desc[t["description"]] = t
        if "id" in t:
            tasks_by_id[t["id"]] = t

    updated_count = 0
    for idx, row in manifest_df.iterrows():
        cid = row["chip_id"]
        y = int(row["year"])
        desc = f"s2_{cid}_{y}"
        tid = str(row["export_task_id"]).strip()

        matched = tasks_by_id.get(tid) or tasks_by_desc.get(desc)
        if matched:
            state = matched.get("state")
            t_id = matched.get("id")
            err_msg = matched.get("error_message", "")

            # Permanent completion invariant: never downgrade COMPLETED tasks
            if row["export_status"] == "COMPLETED" and state != "COMPLETED":
                continue

            new_status = row["export_status"]
            if state == "COMPLETED":
                new_status = "COMPLETED"
            elif state in ["RUNNING"]:
                new_status = "RUNNING"
            elif state in ["READY", "SUBMITTED"]:
                new_status = "SUBMITTED"
            elif state in ["FAILED"]:
                new_status = "FAILED"
            elif state in ["CANCELLED", "CANCELED"]:
                new_status = "CANCELLED"

            changed = (
                new_status != row["export_status"] or
                t_id != row["export_task_id"] or
                (err_msg and err_msg != row["error_message"])
            )
            if changed:
                manifest_df.at[idx, "export_status"] = new_status
                manifest_df.at[idx, "export_task_id"] = t_id
                if err_msg:
                    manifest_df.at[idx, "error_message"] = err_msg
                updated_count += 1

    if updated_count > 0:
        if save_to_disk:
            save_manifest_atomic(manifest_df)
            logger.info(f"Manifest synchronized: {updated_count} status records updated from Earth Engine.")
        else:
            logger.info(f"Manifest synchronized in-memory: {updated_count} status records matched from Earth Engine.")

    return manifest_df, tasks_by_desc, True


def get_active_task_counts(manifest_df):
    """Returns count of active tasks (SUBMITTED + RUNNING) in manifest."""
    return manifest_df["export_status"].isin(["SUBMITTED", "RUNNING"]).sum()


def select_next_unstarted_chips(all_chips_df, manifest_df, batch_size, split=None, stratum=None, max_retries=0):
    """
    Selects the next N chips that have unstarted (or retryable failed) years.
    Ensures 100% duplicate prevention by checking manifest statuses.
    """
    df = all_chips_df.copy()
    if split:
        df = df[df["split"] == split].copy()
    if stratum:
        df = df[df["stratum"] == stratum].copy()

    unstarted_cids = []
    for cid in df["chip_id"]:
        c_man = manifest_df[manifest_df["chip_id"] == cid]
        # Check if all 9 years are already processed
        completed_or_active = c_man["export_status"].isin(["COMPLETED", "SUBMITTED", "RUNNING", "PILOT_AVAILABLE"])
        if completed_or_active.all():
            continue

        # Check if failed tasks exceeded max retries
        failed_rows = c_man[c_man["export_status"] == "FAILED"]
        if not failed_rows.empty and max_retries == 0:
            # If any year failed and max_retries is 0, do not re-select
            continue
        if not failed_rows.empty and (failed_rows["retry_count"].astype(int) >= max_retries).any():
            continue

        unstarted_cids.append(cid)
        if len(unstarted_cids) >= batch_size:
            break

    selected_df = df[df["chip_id"].isin(unstarted_cids)].copy()
    return selected_df


def submit_batch(selected_chips_df, ee, manifest_df, folder=DEFAULT_DRIVE_FOLDER, dry_run=False, pacing_sec=0.25):
    """
    Submits annual export tasks for the selected chips to Google Earth Engine.
    Updates the manifest atomically on each task submission.
    """
    global shutdown_requested
    if len(selected_chips_df) == 0:
        logger.info("No chips eligible for submission.")
        return 0, manifest_df

    n_chips = len(selected_chips_df)
    total_tasks = n_chips * len(ALL_YEARS)

    logger.info("=" * 70)
    logger.info(f"SUBMITTING NEW BATCH: {n_chips} chips ({total_tasks} annual export tasks)")
    logger.info("=" * 70)

    if dry_run:
        logger.info("DRY-RUN MODE: Previewing planned batch without submitting to Earth Engine:")
        for idx, (_, r) in enumerate(selected_chips_df.iterrows(), 1):
            logger.info(f"  [{idx:2d}/{n_chips}] Chip: {r['chip_id']:<15} | Stratum: {r['stratum']} | Split: {r['split']:<5} | Tile: {r['tile']}")
        logger.info("Dry-run preview complete. Zero tasks were submitted.")
        return total_tasks, manifest_df

    # Query live tasks to ensure zero remote duplication
    try:
        active_tasks = ee.data.getTaskList()
        remote_tasks_by_desc = {
            t["description"]: (t.get("id"), t.get("state"))
            for t in active_tasks if "description" in t
        }
    except Exception as e:
        logger.error(f"Cannot establish remote task status reliably before submission: {e}")
        logger.error("Aborting batch submission to prevent duplicate tasks.")
        return 0, manifest_df

    man_idx = {
        (row["chip_id"], int(row["year"])): idx
        for idx, row in manifest_df.iterrows()
    }

    submitted_count = 0
    skipped_count = 0

    for chip_idx, (_, r) in enumerate(selected_chips_df.iterrows(), 1):
        if shutdown_requested:
            logger.warning("Shutdown requested during batch submission. Halting further submissions.")
            break

        cid = r["chip_id"]
        epsg = int(r["epsg"])
        x0 = float(r["x0"])
        y1 = float(r["y1"])

        x_min, x_max = x0, x0 + (CHIP_PX * 10.0)
        y_min, y_max = y1 - (CHIP_PX * 10.0), y1

        aoi_geom = ee.Geometry.Rectangle(
            coords=[x_min, y_min, x_max, y_max],
            proj=f"EPSG:{epsg}",
            geodesic=False
        )
        crs_transform = [10.0, 0.0, x0, 0.0, -10.0, y1]

        for y in ALL_YEARS:
            if shutdown_requested:
                break

            task_desc = f"s2_{cid}_{y}"
            file_prefix = f"{cid}_{y}"
            output_fn = f"full_s2/{y}/{cid}.tif"
            row_i = man_idx.get((cid, y))
            current_status = manifest_df.at[row_i, "export_status"] if row_i is not None else "NOT_STARTED"

            # Check if task already exists on GEE server
            remote_info = remote_tasks_by_desc.get(task_desc)
            if remote_info:
                remote_id, remote_state = remote_info
                if remote_state in ["COMPLETED", "RUNNING", "READY"]:
                    mapped = "COMPLETED" if remote_state == "COMPLETED" else "SUBMITTED"
                    if row_i is not None:
                        manifest_df.at[row_i, "export_task_id"] = remote_id
                        manifest_df.at[row_i, "export_status"] = mapped
                    skipped_count += 1
                    continue

            # Check local manifest
            if current_status in ["COMPLETED", "SUBMITTED", "RUNNING", "PILOT_AVAILABLE"]:
                skipped_count += 1
                continue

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

                if row_i is not None:
                    manifest_df.at[row_i, "export_task_id"] = task.id
                    manifest_df.at[row_i, "export_status"] = "SUBMITTED"
                    manifest_df.at[row_i, "output_filename"] = output_fn
                    manifest_df.at[row_i, "error_message"] = ""

                save_manifest_atomic(manifest_df)
                submitted_count += 1

                if submitted_count % 10 == 0 or submitted_count == total_tasks:
                    logger.info(f"  ✓ [{submitted_count:3d}/{total_tasks}] Submitted {task_desc} -> Task ID: {task.id}")

                if pacing_sec > 0:
                    time.sleep(pacing_sec)

            except Exception as e:
                err_msg = str(e)
                logger.error(f"  ✗ Failed to submit {task_desc}: {err_msg}")
                if row_i is not None:
                    manifest_df.at[row_i, "export_status"] = "FAILED"
                    manifest_df.at[row_i, "error_message"] = err_msg
                    manifest_df.at[row_i, "retry_count"] = int(manifest_df.at[row_i, "retry_count"]) + 1
                    save_manifest_atomic(manifest_df)

    logger.info(f"Batch submission finished. Submitted: {submitted_count}, Skipped: {skipped_count}")
    return submitted_count, manifest_df


def print_manifest_status_summary(manifest_df):
    """Logs a clean tabular status summary of the nationwide pipeline."""
    counts = manifest_df["export_status"].value_counts().to_dict()
    total = len(manifest_df)
    completed = counts.get("COMPLETED", 0)
    running = counts.get("RUNNING", 0)
    submitted = counts.get("SUBMITTED", 0)
    failed = counts.get("FAILED", 0)
    unstarted = counts.get("NOT_STARTED", 0)
    pilot = counts.get("PILOT_AVAILABLE", 0)

    pct_done = (completed / total) * 100

    logger.info("-" * 70)
    logger.info(f"PIPELINE PROGRESS: {completed:,} / {total:,} tasks completed ({pct_done:.2f}%)")
    logger.info(f"  • COMPLETED    : {completed:,} ({completed // 9} complete chips)")
    logger.info(f"  • RUNNING      : {running:,}")
    logger.info(f"  • QUEUED       : {submitted:,}")
    logger.info(f"  • FAILED       : {failed:,}")
    logger.info(f"  • NOT_STARTED  : {unstarted:,} ({unstarted // 9} unstarted chips)")
    logger.info(f"  • Free Disk    : {check_local_disk_space():.2f} GB (Floor: {MIN_DISK_FREE_GB} GB)")
    logger.info("-" * 70)


def run_controller(args):
    """Main continuous controller loop."""
    global shutdown_requested
    perform_startup_checks()
    acquire_process_lock()

    logger.info("Starting Autonomous Sentinel-2 Export Controller...")
    logger.info(f"  • Batch Size (chips)      : {args.batch_size} ({args.batch_size * 9} tasks/batch)")
    logger.info(f"  • Polling Interval        : {args.poll_interval}s")
    logger.info(f"  • Queue Drain Threshold   : {args.drain_threshold} active tasks")
    logger.info(f"  • Destination Drive Folder: {args.folder}")
    logger.info(f"  • Split Filter            : {args.split or 'All splits'}")
    logger.info(f"  • Stratum Filter          : {args.stratum or 'All strata'}")
    logger.info(f"  • Mode                    : {'DRY-RUN' if args.dry_run else 'LIVE SUBMISSION'}")

    ee = initialize_earth_engine(args.project)
    all_chips_df = pd.read_csv(CHIPS_FILE)
    manifest_df = pd.read_csv(MANIFEST_FILE, dtype=str)
    manifest_df["year"] = manifest_df["year"].astype(int)

    # Initial status synchronization
    if args.dry_run:
        manifest_df, _, sync_ok = sync_manifest_with_tasks(ee, manifest_df, save_to_disk=False)
    else:
        manifest_df, _, sync_ok = sync_manifest_with_tasks(ee, manifest_df, save_to_disk=True)

    print_manifest_status_summary(manifest_df)

    # In dry-run mode, immediately preview the next candidate batch and exit
    if args.dry_run:
        logger.info("DRY-RUN MODE ACTIVE: In-memory evaluation (manifest file on disk is NOT modified).")
        active_count = get_active_task_counts(manifest_df)
        logger.info(f"Currently active tasks in GEE queue: {active_count} (Drain threshold: {args.drain_threshold})")
        if active_count > args.drain_threshold:
            logger.info(f"GEE queue is currently active ({active_count} tasks > drain threshold {args.drain_threshold}).")
            logger.info("In live mode, controller will monitor until these tasks finish before submitting the next batch.")
            logger.info("Evaluating candidate chips for the NEXT batch:")

        next_chips = select_next_unstarted_chips(
            all_chips_df=all_chips_df,
            manifest_df=manifest_df,
            batch_size=args.batch_size,
            split=args.split,
            stratum=args.stratum,
            max_retries=args.max_retries
        )
        if len(next_chips) == 0:
            logger.info("No unstarted chips remain eligible for export.")
        else:
            submit_batch(
                selected_chips_df=next_chips,
                ee=ee,
                manifest_df=manifest_df,
                folder=args.folder,
                dry_run=True,
                pacing_sec=0
            )
        logger.info("Dry-run preview complete. Zero tasks submitted, zero manifest modifications on disk.")
        return

    total_submitted_session = 0
    batch_counter = 0

    while not shutdown_requested:
        # 1. Check local disk space safety
        free_gb = check_local_disk_space()
        if free_gb < MIN_DISK_FREE_GB:
            logger.critical(f"Disk space ({free_gb:.2f} GB) reached safety floor ({MIN_DISK_FREE_GB:.2f} GB). Pausing controller.")
            break

        # 2. Sync manifest with live Earth Engine tasks
        manifest_df, _, sync_ok = sync_manifest_with_tasks(ee, manifest_df, save_to_disk=True)

        active_count = get_active_task_counts(manifest_df)
        logger.info(f"Current active tasks in GEE queue: {active_count} (Drain threshold: {args.drain_threshold})")

        # 3. Check if queue has drained sufficiently to submit next batch
        if not sync_ok:
            logger.warning("⚠️ Remote Earth Engine task status could not be established reliably.")
            logger.warning("Refusing to submit new batches or assume an empty queue. Preserving cached manifest and waiting for next cycle.")
        elif active_count <= args.drain_threshold:
            # Check remaining eligible chips
            remaining_chips = select_next_unstarted_chips(
                all_chips_df=all_chips_df,
                manifest_df=manifest_df,
                batch_size=args.batch_size,
                split=args.split,
                stratum=args.stratum,
                max_retries=args.max_retries
            )

            if len(remaining_chips) == 0:
                logger.info("✓ All eligible chips have been submitted! No unstarted chips remain.")
                if active_count == 0:
                    logger.info("✓ All active tasks have finished. Pipeline execution 100% complete.")
                    break
            else:
                batch_counter += 1
                logger.info(f"Queue is clear. Preparing Batch #{batch_counter} ({len(remaining_chips)} chips)...")
                submitted, manifest_df = submit_batch(
                    selected_chips_df=remaining_chips,
                    ee=ee,
                    manifest_df=manifest_df,
                    folder=args.folder,
                    dry_run=args.dry_run,
                    pacing_sec=args.submission_pacing
                )
                total_submitted_session += submitted

                if args.dry_run:
                    logger.info("Dry-run finished. Exiting controller loop.")
                    break

                if args.limit_chips and total_submitted_session >= (args.limit_chips * 9):
                    logger.info(f"Session chip limit reached ({args.limit_chips} chips). Stopping controller.")
                    break

        print_manifest_status_summary(manifest_df)

        # 4. Wait for polling interval before next status check
        if not shutdown_requested:
            logger.info(f"Waiting {args.poll_interval}s before next queue status check...")
            for _ in range(args.poll_interval):
                if shutdown_requested:
                    break
                time.sleep(1)

    logger.info("=" * 70)
    logger.info("CONTROLLER EXECUTION HALTED")
    logger.info(f"  • Total Batches Triggered : {batch_counter}")
    logger.info(f"  • Tasks Submitted This Run: {total_submitted_session}")
    logger.info(f"  • Local Manifest Status   : {MANIFEST_FILE}")
    logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Autonomous Google Earth Engine export controller for nationwide Sentinel-2 chips."
    )
    parser.add_argument("--batch-size", type=int, default=50, help="Number of chips per batch (default: 50 chips = 450 tasks)")
    parser.add_argument("--poll-interval", type=int, default=60, help="Seconds between task status polling (default: 60s)")
    parser.add_argument("--drain-threshold", type=int, default=0, help="Max active tasks in queue before launching next batch (default: 0)")
    parser.add_argument("--split", choices=["train", "val", "test"], help="Filter chips by split")
    parser.add_argument("--stratum", choices=["A", "B", "C", "D", "R"], help="Filter chips by stratum")
    parser.add_argument("--limit-chips", type=int, default=None, help="Stop after submitting N total chips across batches")
    parser.add_argument("--dry-run", action="store_true", help="Preview next batch and queue status without submitting")
    parser.add_argument("--project", default=DEFAULT_PROJECT, help="Google Cloud / Earth Engine project ID")
    parser.add_argument("--folder", default=DEFAULT_DRIVE_FOLDER, help="Google Drive destination folder name")
    parser.add_argument("--max-retries", type=int, default=0, help="Max retries for failed tasks (default: 0 = do not retry)")
    parser.add_argument("--submission-pacing", type=float, default=0.25, help="Seconds to sleep between task submissions (default: 0.25s)")

    args = parser.parse_args()
    run_controller(args)


if __name__ == "__main__":
    main()

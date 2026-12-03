#!/usr/bin/env python3
"""
monitor_s2_exports.py

Monitoring, synchronization, and safe download utility for Sentinel-2 exports.

Features:
- Polls Google Earth Engine Task API for current state of submitted tasks.
- Updates checks/full_s2_export_manifest.csv with real-time task statuses (COMPLETED, RUNNING, FAILED, etc.).
- Verifies remote Google Drive presence and file sizes using the Google Drive API.
- Implements disk-safe, controlled downloading from Drive into full_s2/{year}/{chip_id}.tif.
- Continuous watch mode (--watch) with configurable refresh interval.
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
import pandas as pd
import shutil

BASE_DIR = Path("/Users/ashi/ResearchPaper/india_lulc")
MANIFEST_FILE = BASE_DIR / "checks" / "full_s2_export_manifest.csv"
FULL_S2_DIR = BASE_DIR / "full_s2"
DEFAULT_PROJECT = "ageless-parity-491011-n7"
DEFAULT_DRIVE_FOLDER = "india_s2_chips_full"
CREDS_PATH = Path("/Users/ashi/.config/earthengine/credentials")
MIN_DISK_FREE_GB = 2.0


def initialize_ee(project_id=None):
    """Initializes Google Earth Engine."""
    try:
        import ee
    except ImportError:
        print("Error: earthengine-api not installed.")
        sys.exit(1)

    proj = project_id or DEFAULT_PROJECT
    try:
        ee.Initialize(project=proj)
        return ee
    except Exception as e:
        print(f"Warning: Failed to initialize Earth Engine ({e}).")
        return None


def get_drive_service():
    """Initializes Google Drive v3 API using existing Earth Engine OAuth credentials."""
    if not CREDS_PATH.exists():
        return None
    try:
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build
        from ee import oauth

        with open(CREDS_PATH) as f:
            creds_json = json.load(f)

        oauth_creds = Credentials(
            token=None,
            refresh_token=creds_json["refresh_token"],
            token_uri="https://oauth2.googleapis.com/token",
            client_id=oauth.CLIENT_ID,
            client_secret=oauth.CLIENT_SECRET,
            scopes=creds_json.get("scopes")
        )
        return build("drive", "v3", credentials=oauth_creds)
    except Exception as e:
        print(f"Note: Drive service initialization failed: {e}")
        return None


def get_drive_folder_id(drive_service, folder_name):
    """Finds Google Drive folder ID by name."""
    if not drive_service:
        return None
    try:
        res = drive_service.files().list(
            q=f"name = '{folder_name}' and mimeType = 'application/vnd.google-apps.folder' and trashed = false",
            fields="files(id, name)"
        ).execute()
        files = res.get("files", [])
        if files:
            return files[0]["id"]
    except Exception as e:
        print(f"Error querying folder '{folder_name}': {e}")
    return None


def list_drive_folder_files(drive_service, folder_id):
    """Lists all files inside a Drive folder."""
    if not drive_service or not folder_id:
        return {}
    files_map = {}
    page_token = None
    try:
        while True:
            res = drive_service.files().list(
                q=f"'{folder_id}' in parents and trashed = false",
                pageSize=1000,
                fields="nextPageToken, files(id, name, size, md5Checksum)",
                pageToken=page_token
            ).execute()
            for f in res.get("files", []):
                files_map[f["name"]] = f
            page_token = res.get("nextPageToken")
            if not page_token:
                break
    except Exception as e:
        print(f"Error listing files in Drive folder: {e}")
    return files_map


def check_local_disk_space():
    """Returns free disk space in GB for the workspace volume."""
    stat = shutil.disk_usage(BASE_DIR)
    return stat.free / (1024 ** 3)


def sync_manifest_with_tasks(ee, manifest_df):
    """Synchronizes manifest statuses with live Earth Engine task list."""
    if not ee:
        return manifest_df, {}

    try:
        tasks = ee.data.getTaskList()
    except Exception as e:
        print(f"Warning: Failed to retrieve Earth Engine task list: {e}")
        return manifest_df, {}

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

        matched_task = tasks_by_id.get(tid) or tasks_by_desc.get(desc)
        if matched_task:
            state = matched_task.get("state")
            t_id = matched_task.get("id")
            err_msg = matched_task.get("error_message", "")

            # Map GEE states to manifest status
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

    return manifest_df, tasks_by_desc


def print_status_summary(manifest_df, drive_files_count=None):
    """Prints a formatted summary of manifest and export states."""
    status_counts = manifest_df["export_status"].value_counts().to_dict()
    free_gb = check_local_disk_space()

    print("\n" + "=" * 70)
    print("SENTINEL-2 EXPORT PIPELINE STATUS SUMMARY")
    print("=" * 70)
    print(f"  • Total Manifest Rows     : {len(manifest_df):,}")
    print(f"  • Completed Tasks         : {status_counts.get('COMPLETED', 0):,}")
    print(f"  • Running Tasks           : {status_counts.get('RUNNING', 0):,}")
    print(f"  • Submitted / Queued      : {status_counts.get('SUBMITTED', 0):,}")
    print(f"  • Failed Tasks            : {status_counts.get('FAILED', 0):,}")
    print(f"  • Cancelled Tasks         : {status_counts.get('CANCELLED', 0):,}")
    print(f"  • Pilot Available         : {status_counts.get('PILOT_AVAILABLE', 0):,}")
    print(f"  • Unstarted Tasks         : {status_counts.get('NOT_STARTED', 0):,}")
    if drive_files_count is not None:
        print(f"  • Remote Drive Files Found: {drive_files_count:,}")
    print(f"  • Local Free Disk Space   : {free_gb:.2f} GB (Safety floor: {MIN_DISK_FREE_GB} GB)")
    print("=" * 70 + "\n")


def download_completed_files(drive_service, folder_id, manifest_df, chip_ids=None, years=None):
    """
    Safely downloads completed files from Google Drive to local destination full_s2/{year}/{chip_id}.tif.
    Enforces local disk safety checks before each file.
    """
    if not drive_service or not folder_id:
        print("Drive service or folder ID not available for download.")
        return 0

    from googleapiclient.http import MediaIoBaseDownload
    import io

    drive_files = list_drive_folder_files(drive_service, folder_id)
    print(f"Found {len(drive_files)} files in Google Drive folder.")

    # Filter target rows
    targets = manifest_df[manifest_df["export_status"] == "COMPLETED"].copy()
    if chip_ids:
        targets = targets[targets["chip_id"].isin(chip_ids)]
    if years:
        targets = targets[targets["year"].isin(years)]

    print(f"Identified {len(targets)} completed rasters eligible for download.")
    downloaded_count = 0

    for idx, row in targets.iterrows():
        cid = row["chip_id"]
        y = int(row["year"])
        expected_drive_name = f"{cid}_{y}.tif"
        target_local_dir = FULL_S2_DIR / str(y)
        target_local_file = target_local_dir / f"{cid}.tif"

        # Check if remote file exists in Drive
        drive_file = drive_files.get(expected_drive_name)
        if not drive_file:
            continue

        file_size = int(drive_file.get("size", 0))

        # Check if already downloaded and verified
        if target_local_file.exists() and target_local_file.stat().st_size == file_size:
            continue

        # Check local disk safety
        free_gb = check_local_disk_space()
        if free_gb < MIN_DISK_FREE_GB:
            print(f"⚠️  LOCAL DISK SAFETY LIMIT REACHED ({free_gb:.2f} GB free < {MIN_DISK_FREE_GB} GB floor). Halting download.")
            break

        target_local_dir.mkdir(parents=True, exist_ok=True)
        request = drive_service.files().get_media(fileId=drive_file["id"])
        temp_file = target_local_file.with_suffix(".tmp")
        with open(temp_file, "wb") as fh:
            downloader = MediaIoBaseDownload(fh, request, chunksize=2 * 1024 * 1024)
            done = False
            while not done:
                _, done = downloader.next_chunk()

        temp_file.replace(target_local_file)
        downloaded_count += 1
        print(f"  ✓ Downloaded [{downloaded_count}]: {target_local_file.relative_to(BASE_DIR)} ({file_size / (1024*1024):.2f} MB)")

    print(f"\nDownload sync complete. New files downloaded: {downloaded_count}")
    return downloaded_count


def main():
    parser = argparse.ArgumentParser(description="Monitor and sync Google Earth Engine Sentinel-2 exports.")
    parser.add_argument("--project", default=DEFAULT_PROJECT, help="Earth Engine / Google Cloud project ID")
    parser.add_argument("--folder", default=DEFAULT_DRIVE_FOLDER, help="Google Drive destination folder name")
    parser.add_argument("--manifest", default=str(MANIFEST_FILE), help="Path to full_s2_export_manifest.csv")
    parser.add_argument("--watch", action="store_true", help="Continuously poll until active tasks finish")
    parser.add_argument("--interval", type=int, default=15, help="Polling interval in seconds for --watch")
    parser.add_argument("--download", action="store_true", help="Download completed files from Google Drive to full_s2/")
    parser.add_argument("--chip-ids", nargs="+", help="Filter chips for status display or download")
    parser.add_argument("--years", nargs="+", type=int, help="Filter years for download")

    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        print(f"Manifest file not found at {manifest_path}. Run export_chips_s2.py first.")
        sys.exit(1)

    ee = initialize_ee(args.project)
    drive_service = get_drive_service()
    folder_id = get_drive_folder_id(drive_service, args.folder) if drive_service else None

    while True:
        manifest_df = pd.read_csv(manifest_path, dtype=str)
        manifest_df["year"] = manifest_df["year"].astype(int)

        manifest_df, _ = sync_manifest_with_tasks(ee, manifest_df)
        # Atomically save updated manifest
        tmp_path = manifest_path.with_suffix(".csv.tmp")
        manifest_df.to_csv(tmp_path, index=False)
        tmp_path.replace(manifest_path)

        drive_files_count = None
        if drive_service and folder_id:
            drive_files = list_drive_folder_files(drive_service, folder_id)
            drive_files_count = len(drive_files)

        print_status_summary(manifest_df, drive_files_count)

        if args.download and drive_service and folder_id:
            download_completed_files(
                drive_service=drive_service,
                folder_id=folder_id,
                manifest_df=manifest_df,
                chip_ids=args.chip_ids,
                years=args.years
            )

        if not args.watch:
            break

        # Check if there are still active tasks
        active_counts = manifest_df["export_status"].isin(["SUBMITTED", "RUNNING"]).sum()
        if active_counts == 0:
            print("✓ All submitted tasks have finished processing.")
            break

        print(f"Sleeping {args.interval}s before next refresh... ({active_counts} active tasks remaining)")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()


import sys
import time
import shutil
import subprocess
from pathlib import Path
from datetime import datetime
import pandas as pd

BASE = Path("/Users/ashi/ResearchPaper/india_lulc")
MANIFEST = BASE / "checks/full_s2_export_manifest.csv"
CHIPS = BASE / "chips.csv"
EXPORTER = BASE / "export_chips_s2.py"
MONITOR = BASE / "monitor_s2_exports.py"

BATCH_SIZE = 5
POLL_INTERVAL = 60

def load_manifest():
    df = pd.read_csv(MANIFEST, dtype=str)
    df["year"] = df["year"].astype(int)
    return df

def run_command(command):
    print("\nRunning:", " ".join(map(str, command)), flush=True)
    subprocess.run(command, cwd=BASE, check=True)

def main():
    for path in [MANIFEST, CHIPS, EXPORTER, MONITOR]:
        if not path.exists():
            raise FileNotFoundError(f"Required file missing: {path}")

    backup = MANIFEST.with_name(
        f"full_s2_export_manifest_backup_{datetime.now():%Y%m%d_%H%M%S}.csv"
    )
    shutil.copy2(MANIFEST, backup)
    print(f"Manifest backup created: {backup}", flush=True)

    chips = pd.read_csv(CHIPS, dtype={"chip_id": str})
    manifest = load_manifest()

    if len(manifest) != 13500:
        raise RuntimeError(f"Expected 13,500 manifest rows; found {len(manifest)}")

    if manifest.duplicated(["chip_id", "year"]).any():
        raise RuntimeError("Duplicate chip-year records detected. Stopping.")

    batch_number = 0

    while True:
        manifest = load_manifest()
        pending = manifest[manifest["export_status"] == "NOT_STARTED"]

        if pending.empty:
            break

        pending_ids = set(pending["chip_id"])
        selected_ids = [
            cid for cid in chips["chip_id"].tolist()
            if cid in pending_ids
        ][:BATCH_SIZE]

        if not selected_ids:
            break

        before = len(pending)
        batch_number += 1

        print("\n" + "=" * 65, flush=True)
        print(f"BATCH {batch_number}", flush=True)
        print("Selected chips:", selected_ids, flush=True)
        print("Unstarted chip-years before batch:", before, flush=True)
        print("=" * 65, flush=True)

        run_command([
            sys.executable, str(EXPORTER),
            "--chip-ids", *selected_ids,
            "--resume"
        ])

        run_command([
            sys.executable, str(MONITOR),
            "--watch",
            "--interval", str(POLL_INTERVAL)
        ])

        manifest = load_manifest()
        after = int((manifest["export_status"] == "NOT_STARTED").sum())

        print(f"\nBatch {batch_number} finished.", flush=True)
        print(f"Unstarted before: {before}", flush=True)
        print(f"Unstarted after:  {after}", flush=True)

        if after >= before:
            raise RuntimeError(
                "No progress detected. Stopping to avoid an endless loop. "
                "Inspect the manifest and task logs before restarting."
            )

    manifest = load_manifest()

    print("\n" + "=" * 65)
    print("EXPORT ORCHESTRATION FINISHED")
    print("=" * 65)
    print(manifest["export_status"].value_counts().to_string())
    print("\nFailed records:")
    failed = manifest[manifest["export_status"] == "FAILED"]
    if failed.empty:
        print("None")
    else:
        print(failed[
            ["chip_id", "year", "export_task_id", "error_message"]
        ].to_string(index=False))

    print("\nManifest backup:", backup)
    print("The pilot files remain in pilot_s2/.")
    print("Review failed records before declaring the dataset complete.")

if __name__ == "__main__":
    main()

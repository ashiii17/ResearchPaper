# Sentinel-2 Nationwide Export Pipeline — India Urban-Change (2017–2025)

This document provides complete instructions for starting, monitoring, resuming, and validating the nationwide 10 m Sentinel-2 surface reflectance chip export across India.

---

## 1. Pipeline Overview & Specifications

- **Target Dataset**: 1,500 stratified 5 km $\times$ 5 km chips across India (defined in [`chips.csv`](file:///Users/ashi/ResearchPaper/india_lulc/chips.csv)).
- **Time Horizon**: 9 calendar years (**2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025**).
- **Total Export Volumes**: $1,500\text{ chips} \times 9\text{ years} = 13,500\text{ annual rasters}$.
- **Sensor & Collection**: `COPERNICUS/S2_SR_HARMONIZED` (Level-2A surface reflectance).
- **Spectral Bands (7 bands, uint16)**:
  - Band 1: `B2` (Blue, 490 nm, 10 m)
  - Band 2: `B3` (Green, 560 nm, 10 m)
  - Band 3: `B4` (Red, 665 nm, 10 m)
  - Band 4: `B8` (NIR, 842 nm, 10 m)
  - Band 5: `B11` (SWIR1, 1610 nm, resampled to 10 m)
  - Band 6: `B12` (SWIR2, 2190 nm, resampled to 10 m)
  - Band 7: `n_obs` (Count of valid cloud-free observations contributing to annual median; 0 = unobserved)
- **Grid Alignment**: 10 m resolution, $500 \times 500$ pixels, exact affine transform `[10, 0, x0, 0, -10, y1]`, matching [`labels/<chip_id>.tif`](file:///Users/ashi/ResearchPaper/india_lulc/labels/) pixel-for-pixel.
- **Export Destination**:
  - Remote: Google Drive folder `india_s2_chips_full/` (named `<chip_id>_<year>.tif`).
  - Local Partitioned Structure: `full_s2/{year}/{chip_id}.tif`.
  - Pilot Isolation: Existing pilot data is preserved untouched in `pilot_s2/`.

---

## 2. Resource, Storage & Quota Guardrails

- **File Size per Raster**: ~3.02 MB (uint16 GeoTIFF with Deflate compression).
- **Total Storage (13,500 rasters)**:
  - Remote Google Drive: **~40.8 GB**.
  - 5-Chip Test Batch (45 rasters): **~136 MB**.
- **Local Disk Safety Floor**: Maintained strictly above **2.0 GB free** on local disk. Rasters are exported directly to Google Drive, and downloaded selectively/in batches as needed to protect local drive capacity.
- **Recommended Batch Size**: **20 to 50 chips per batch** (180 to 450 GEE tasks) to respect Earth Engine task queue limits and avoid timeouts.

---

## 3. Operational Workflow

### Step 1: Pre-Flight Dry Run
Inspect task count, storage estimates, and parameter validations without submitting to GEE:
```bash
./.venv/bin/python export_chips_s2.py --batch-size 25 --dry-run
```

### Step 2: Submit an Export Batch
Submit a batch of chips to Google Earth Engine:
```bash
# Submit next unstarted batch of 25 chips with resume protection
./.venv/bin/python export_chips_s2.py --batch-size 25 --resume

# Or submit specific chip IDs
./.venv/bin/python export_chips_s2.py --chip-ids 45R_r149_c79 45Q_r56_c40 --resume

# Or filter by stratum or split
./.venv/bin/python export_chips_s2.py --stratum A --batch-size 20 --resume
```

### Step 3: Monitor Export Status & Sync Manifest
Poll active Earth Engine tasks and update the manifest ([`checks/full_s2_export_manifest.csv`](file:///Users/ashi/ResearchPaper/india_lulc/checks/full_s2_export_manifest.csv)):
```bash
# Check status once
./.venv/bin/python monitor_s2_exports.py

# Live watch mode (refreshes every 20 seconds until active tasks complete)
./.venv/bin/python monitor_s2_exports.py --watch --interval 20
```

### Step 4: Controlled Local Download
Download completed rasters from Google Drive into `full_s2/{year}/{chip_id}.tif`:
```bash
# Download completed rasters for a specific batch
./.venv/bin/python monitor_s2_exports.py --download --chip-ids 45R_r149_c79 45Q_r56_c40
```

### Step 5: Validate Downloaded Rasters
Verify 100% geometric alignment, CRS, band count, and data quality against labels:
```bash
# Validate local full_s2 rasters and generate validation reports
./.venv/bin/python validate_full_s2.py --chip-ids 45R_r149_c79 45Q_r56_c40
```
Reports are written to:
- Executive Summary: [`checks/full_s2_export_validation_report.txt`](file:///Users/ashi/ResearchPaper/india_lulc/checks/full_s2_export_validation_report.txt)
- Machine-Readable Metrics: [`checks/full_s2_export_validation.csv`](file:///Users/ashi/ResearchPaper/india_lulc/checks/full_s2_export_validation.csv)

### Step 6: Resume or Retry
- **Resume mode** (`--resume`): Automatically skips any chip-year that is already `SUBMITTED`, `RUNNING`, `COMPLETED`, or `PILOT_AVAILABLE`.
- **Retry failed mode** (`--retry-failed`): Re-submits tasks flagged as `FAILED` in the manifest and increments their `retry_count`.


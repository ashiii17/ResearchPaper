#!/usr/bin/env python3
"""
dataset.py

PyTorch / NumPy Spatiotemporal Dataset and DataLoader module for Sentinel-2 India Urban-Change Research:
Project: "A Transformer–ConvLSTM Framework for Satellite-Based Urban Change Detection
          and Multi-Horizon Growth Forecasting Using Sentinel-2 Time Series."

Key Classes:
1. Sentinel2TimeSeriesDataset:
   - Core 9-year spatiotemporal time-series dataset (2017–2025).
   - Loads all 9 annual images in strict chronological order.
   - Preserves 7-band structure: [B2, B3, B4, B8, B11, B12, n_obs].
   - Converts Esri Class 7 to binary built-up = 1.
   - Converts valid other land-cover classes {1, 2, 4, 5, 8, 9, 11} to 0.
   - Masks NoData (Class 0), Clouds (Class 10), and zero-observation pixels (n_obs == 0) to IGNORE_INDEX (255).
   - Generates explicit valid_mask (1.0 = valid, 0.0 = invalid/masked).
   - Strict spatial alignment verification (CRS, transform, dimensions, bounds).
   - Scientific, configurable normalization (standardization or physical reflectance scaling).
   - Lazy rasterio window reads; zero batch-loading of full dataset into RAM.
2. Sentinel2SegmentationDataset: Single-year built-up segmentation (Task A).
3. Sentinel2ChangeDataset: Bi-temporal pairwise change detection (Task B: t1 -> t2).
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    Dataset = object
    DataLoader = None


# Default project directories
BASE_DIR = Path("/Users/ashi/ResearchPaper/india_lulc")
DEFAULT_CHIPS_CSV = BASE_DIR / "chips.csv"
DEFAULT_LABELS_DIR = BASE_DIR / "labels"
DEFAULT_S2_DIR = BASE_DIR / "full_s2"

ALL_YEARS = list(range(2017, 2026))  # 2017..2025 (9 years)
CHIP_SIZE = 500  # 500 x 500 pixels @ 10m native resolution

# Class definitions based on legend.json and project specifications
BUILT_CLASS = 7       # Esri Built Area
NODATA_CLASS = 0      # Unclassified / NoData
CLOUD_CLASS = 10      # Persistent Cloud Cover
IGNORE_INDEX = 255    # Loss ignore index

VALID_NONBUILT_CLASSES = {1, 2, 4, 5, 8, 9, 11}

# Band definitions
SPECTRAL_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]
ALL_BANDS = SPECTRAL_BANDS + ["n_obs"]  # 7 bands

# Scientifically derived normalization statistics (Sentinel-2 L2A SR, scale 0..10,000)
# Computed strictly on training-split chips (23 complete local train chips, 207 rasters, 51.75M pixels)
# Never computed using validation or test data to prevent data leakage.
TRAIN_SPECTRAL_MEAN = np.array([733.47, 982.21, 1067.46, 2515.98, 2240.87, 1602.84], dtype=np.float32)
TRAIN_SPECTRAL_STD  = np.array([628.96, 645.21,  720.84,  642.58,  710.92,  728.72], dtype=np.float32)


def verify_raster_pair(s2_src: rasterio.io.DatasetReader, label_src: rasterio.io.DatasetReader,
                       chip_id: str = "", year: Optional[int] = None) -> bool:
    """
    Verifies pixel dimensions (500x500), CRS matching, and affine transform alignment
    between Sentinel-2 imagery and label raster. Raises ValueError if alignment fails.
    """
    ctx = f"chip '{chip_id}' (year {year})" if year else f"chip '{chip_id}'"
    if s2_src.shape != (CHIP_SIZE, CHIP_SIZE):
        raise ValueError(f"S2 dimension mismatch for {ctx}: expected (500, 500), got {s2_src.shape}")
    if label_src.shape != (CHIP_SIZE, CHIP_SIZE):
        raise ValueError(f"Label dimension mismatch for {ctx}: expected (500, 500), got {label_src.shape}")
    if s2_src.crs != label_src.crs:
        raise ValueError(f"CRS mismatch for {ctx}: S2={s2_src.crs} vs Label={label_src.crs}")
    
    t_s2 = s2_src.transform
    t_lbl = label_src.transform
    for attr in ["a", "b", "c", "d", "e", "f"]:
        if abs(getattr(t_s2, attr) - getattr(t_lbl, attr)) > 1e-4:
            raise ValueError(f"Transform mismatch at '{attr}' for {ctx}: S2={t_s2} vs Label={t_lbl}")
    
    # Check bounding box alignment if available
    if hasattr(s2_src, "bounds") and hasattr(label_src, "bounds"):
        b_s2 = s2_src.bounds
        b_lbl = label_src.bounds
        for attr in ["left", "bottom", "right", "top"]:
            if abs(getattr(b_s2, attr) - getattr(b_lbl, attr)) > 1e-3:
                raise ValueError(f"Bounds mismatch at '{attr}' for {ctx}: S2={b_s2} vs Label={b_lbl}")
            
    return True


def normalize_sentinel2(
    spectral: np.ndarray,
    n_obs: np.ndarray,
    norm_mode: str = "standardize",
    include_nobs_feature: bool = True
) -> np.ndarray:
    """
    Applies scientifically appropriate normalization to Sentinel-2 surface reflectance.
    
    Args:
        spectral: (6, H, W) float32 reflectance in scale [0, 10,000]
        n_obs: (H, W) float32 clear observation counts
        norm_mode: 'standardize' ((x - mean)/std), 'scale' (x / 10000.0), or 'none'
        include_nobs_feature: If True, appends normalized n_obs as 7th channel
        
    Returns:
        (7, H, W) or (6, H, W) normalized float32 array
    """
    spectral = spectral.copy()
    if norm_mode == "standardize":
        # Channel-wise Z-score standardization using training-split statistics
        spectral = (spectral - TRAIN_SPECTRAL_MEAN[:, None, None]) / TRAIN_SPECTRAL_STD[:, None, None]
    elif norm_mode == "scale":
        # Physical reflectance scaling [0, 1.0]
        spectral = spectral / 10000.0
    elif norm_mode == "none":
        pass
    else:
        raise ValueError(f"Unknown norm_mode: '{norm_mode}'. Must be 'standardize', 'scale', or 'none'.")

    if include_nobs_feature:
        # Scale observation counts: dividing by 100.0 clips typical yearly counts (~20-150) to [0, 1.0]
        n_obs_norm = np.clip(n_obs / 100.0, 0.0, 1.0)[None, :, :]
        return np.concatenate([spectral, n_obs_norm], axis=0).astype(np.float32)
    else:
        return spectral.astype(np.float32)


class Sentinel2TimeSeriesDataset(Dataset):
    """
    Spatiotemporal 9-Year Sentinel-2 Time Series Dataset for Urban Change & Growth Forecasting.
    
    Loads all nine annual images (2017–2025) and corresponding nine annual label maps
    in strict chronological order for each spatially disjoint chip.
    
    Tensor Shapes per Sample:
      - 'images'     : (T=9, C=7, H, W) float32 normalized imagery
      - 'targets'    : (T=9, H, W) int64 binary built-up (1=built, 0=non-built, 255=ignore)
      - 'valid_masks': (T=9, H, W) float32 mask (1.0=valid, 0.0=ignore)
      - 'n_obs'      : (T=9, H, W) int32 raw observation counts
      - 'raw_labels' : (T=9, H, W) uint8 original Esri LULC classes (1..11, 0)
      - 'years'      : (T=9) int64 years array [2017..2025]
    """

    def __init__(
        self,
        chips_csv: Union[str, Path] = DEFAULT_CHIPS_CSV,
        s2_dir: Union[str, Path] = DEFAULT_S2_DIR,
        labels_dir: Union[str, Path] = DEFAULT_LABELS_DIR,
        split: str = "train",
        stratum: Optional[str] = None,
        years: Optional[List[int]] = None,
        patch_size: Optional[int] = None,
        norm_mode: str = "standardize",
        include_nobs_feature: bool = True,
        verify_alignment: bool = True
    ):
        self.chips_csv = Path(chips_csv)
        self.s2_dir = Path(s2_dir)
        self.labels_dir = Path(labels_dir)
        self.split = split
        self.stratum = stratum
        self.years = years or ALL_YEARS
        self.patch_size = patch_size
        self.norm_mode = norm_mode
        self.include_nobs_feature = include_nobs_feature
        self.verify_alignment = verify_alignment

        if not self.chips_csv.exists():
            raise FileNotFoundError(f"Chips file not found: {self.chips_csv}")
        if not self.labels_dir.exists():
            raise FileNotFoundError(f"Labels directory not found: {self.labels_dir}")
        if not self.s2_dir.exists():
            raise FileNotFoundError(f"Sentinel-2 directory not found: {self.s2_dir}")

        # Load chip assignments and filter strictly by split
        df = pd.read_csv(self.chips_csv)
        if self.split:
            df = df[df["split"] == self.split].copy()
        if self.stratum:
            df = df[df["stratum"] == self.stratum].copy()

        # Build index of chips that have all required annual rasters locally complete
        self.samples = []
        for _, r in df.iterrows():
            cid = r["chip_id"]
            lbl_file = self.labels_dir / f"{cid}.tif"
            if not lbl_file.exists():
                continue

            # Verify all years exist locally
            year_paths = {}
            complete = True
            for y in self.years:
                # Primary path: full_s2/{year}/{chip_id}.tif
                p1 = self.s2_dir / str(y) / f"{cid}.tif"
                # Fallback path: s2_dir/{chip_id}_{year}.tif
                p2 = self.s2_dir / f"{cid}_{y}.tif"
                if p1.exists():
                    year_paths[y] = p1
                elif p2.exists():
                    year_paths[y] = p2
                else:
                    complete = False
                    break

            if complete:
                self.samples.append({
                    "chip_id": cid,
                    "stratum": r["stratum"],
                    "split": r["split"],
                    "tile": r["tile"],
                    "epsg": int(r["epsg"]),
                    "x0": float(r["x0"]),
                    "y1": float(r["y1"]),
                    "label_path": lbl_file,
                    "s2_paths": year_paths
                })

        # Sort samples deterministically
        self.samples.sort(key=lambda s: s["chip_id"])

    def __len__(self) -> int:
        return len(self.samples)

    def _resolve_window(self) -> Optional[Window]:
        """Generates a spatial crop window consistent across all time steps."""
        if self.patch_size and self.patch_size < CHIP_SIZE:
            max_off = CHIP_SIZE - self.patch_size
            r_off = np.random.randint(0, max_off + 1)
            c_off = np.random.randint(0, max_off + 1)
            return Window(col_off=c_off, row_off=r_off, width=self.patch_size, height=self.patch_size)
        return None

    def __getitem__(self, idx: int) -> Dict[str, Union[np.ndarray, "torch.Tensor", str, int]]:
        meta = self.samples[idx]
        cid = meta["chip_id"]
        window = self._resolve_window()

        images_t = []
        targets_t = []
        valid_masks_t = []
        n_obs_t = []
        raw_labels_t = []

        # Open label raster stack once
        with rasterio.open(meta["label_path"]) as lbl_src:
            for y in self.years:
                s2_path = meta["s2_paths"][y]
                band_idx_label = y - 2016  # 2017 -> Band 1, 2025 -> Band 9

                # Read 7-band Sentinel-2 imagery
                with rasterio.open(s2_path) as s2_src:
                    if self.verify_alignment and y == self.years[0]:
                        verify_raster_pair(s2_src, lbl_src, chip_id=cid, year=y)
                    s2_raw = s2_src.read(window=window).astype(np.float32)  # (7, H, W)

                # Read annual label band from stack
                lbl_raw = lbl_src.read(band_idx_label, window=window).astype(np.uint8)  # (H, W)

                spectral = s2_raw[:6]  # (6, H, W)
                nobs = s2_raw[6]       # (H, W)

                # Normalize spectral imagery
                norm_img = normalize_sentinel2(
                    spectral=spectral,
                    n_obs=nobs,
                    norm_mode=self.norm_mode,
                    include_nobs_feature=self.include_nobs_feature
                )  # (7, H, W) or (6, H, W)

                # Construct ground-truth binary built-up target:
                # 1 = Built-up (class 7)
                # 0 = Valid other land cover {1, 2, 4, 5, 8, 9, 11}
                # 255 = Ignore (class 0 NoData, class 10 Clouds, or n_obs == 0)
                target = np.zeros_like(lbl_raw, dtype=np.int64)
                target[lbl_raw == BUILT_CLASS] = 1

                # Mask out NoData (0), Clouds (10), and zero-observation pixels (n_obs == 0)
                invalid_mask = (lbl_raw == NODATA_CLASS) | (lbl_raw == CLOUD_CLASS) | (nobs == 0)
                target[invalid_mask] = IGNORE_INDEX

                # Valid mask: 1.0 where valid, 0.0 where masked/ignored
                valid_mask = (~invalid_mask).astype(np.float32)

                images_t.append(norm_img)
                targets_t.append(target)
                valid_masks_t.append(valid_mask)
                n_obs_t.append(nobs.astype(np.int32))
                raw_labels_t.append(lbl_raw)

        # Stack across time dimension T = 9
        images_arr = np.stack(images_t, axis=0)       # (T, C, H, W)
        targets_arr = np.stack(targets_t, axis=0)     # (T, H, W)
        valid_masks_arr = np.stack(valid_masks_t, axis=0)  # (T, H, W)
        n_obs_arr = np.stack(n_obs_t, axis=0)         # (T, H, W)
        raw_labels_arr = np.stack(raw_labels_t, axis=0)  # (T, H, W)
        years_arr = np.array(self.years, dtype=np.int64) # (T,)

        out = {
            "images": torch.from_numpy(images_arr) if HAS_TORCH else images_arr,
            "targets": torch.from_numpy(targets_arr) if HAS_TORCH else targets_arr,
            "valid_masks": torch.from_numpy(valid_masks_arr) if HAS_TORCH else valid_masks_arr,
            "n_obs": torch.from_numpy(n_obs_arr) if HAS_TORCH else n_obs_arr,
            "raw_labels": torch.from_numpy(raw_labels_arr) if HAS_TORCH else raw_labels_arr,
            "years": torch.from_numpy(years_arr) if HAS_TORCH else years_arr,
            "chip_id": cid,
            "stratum": meta["stratum"],
            "split": meta["split"],
            "tile": meta["tile"],
            "epsg": meta["epsg"]
        }
        return out


class Sentinel2SegmentationDataset(Dataset):
    """
    Single-Year Built-Up Semantic Segmentation Dataset (Task A).
    Pairs Sentinel-2 annual composite at year t with matching Esri label at year t.
    """

    def __init__(
        self,
        chips_csv: Union[str, Path] = DEFAULT_CHIPS_CSV,
        s2_dir: Union[str, Path] = DEFAULT_S2_DIR,
        labels_dir: Union[str, Path] = DEFAULT_LABELS_DIR,
        split: str = "train",
        years: Optional[List[int]] = None,
        patch_size: Optional[int] = None,
        norm_mode: str = "standardize",
        include_nobs_feature: bool = True
    ):
        self.chips_csv = Path(chips_csv)
        self.s2_dir = Path(s2_dir)
        self.labels_dir = Path(labels_dir)
        self.split = split
        self.years = years or ALL_YEARS
        self.patch_size = patch_size
        self.norm_mode = norm_mode
        self.include_nobs_feature = include_nobs_feature

        df = pd.read_csv(self.chips_csv)
        if self.split:
            df = df[df["split"] == self.split].copy()

        self.samples = []
        for _, r in df.iterrows():
            cid = r["chip_id"]
            lbl_file = self.labels_dir / f"{cid}.tif"
            if not lbl_file.exists():
                continue

            for y in self.years:
                p1 = self.s2_dir / str(y) / f"{cid}.tif"
                p2 = self.s2_dir / f"{cid}_{y}.tif"
                s2_file = p1 if p1.exists() else (p2 if p2.exists() else None)
                if s2_file:
                    self.samples.append({
                        "chip_id": cid,
                        "stratum": r["stratum"],
                        "split": r["split"],
                        "year": y,
                        "s2_path": s2_file,
                        "label_path": lbl_file
                    })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Union[np.ndarray, "torch.Tensor", str, int]]:
        meta = self.samples[idx]
        year = meta["year"]
        band_idx_label = year - 2016

        window = None
        if self.patch_size and self.patch_size < CHIP_SIZE:
            max_off = CHIP_SIZE - self.patch_size
            r_off = np.random.randint(0, max_off + 1)
            c_off = np.random.randint(0, max_off + 1)
            window = Window(col_off=c_off, row_off=r_off, width=self.patch_size, height=self.patch_size)

        with rasterio.open(meta["s2_path"]) as s2_src:
            s2_raw = s2_src.read(window=window).astype(np.float32)

        with rasterio.open(meta["label_path"]) as lbl_src:
            lbl_raw = lbl_src.read(band_idx_label, window=window).astype(np.uint8)

        spectral = s2_raw[:6]
        nobs = s2_raw[6]

        norm_img = normalize_sentinel2(
            spectral=spectral,
            n_obs=nobs,
            norm_mode=self.norm_mode,
            include_nobs_feature=self.include_nobs_feature
        )

        target = np.zeros_like(lbl_raw, dtype=np.int64)
        target[lbl_raw == BUILT_CLASS] = 1
        invalid_mask = (lbl_raw == NODATA_CLASS) | (lbl_raw == CLOUD_CLASS) | (nobs == 0)
        target[invalid_mask] = IGNORE_INDEX
        valid_mask = (~invalid_mask).astype(np.float32)

        out = {
            "image": torch.from_numpy(norm_img) if HAS_TORCH else norm_img,
            "target": torch.from_numpy(target) if HAS_TORCH else target,
            "valid_mask": torch.from_numpy(valid_mask) if HAS_TORCH else valid_mask,
            "n_obs": torch.from_numpy(nobs.astype(np.int32)) if HAS_TORCH else nobs.astype(np.int32),
            "chip_id": meta["chip_id"],
            "year": year,
            "stratum": meta["stratum"]
        }
        return out


class Sentinel2ChangeDataset(Dataset):
    """
    Bi-Temporal Pairwise Change Detection Dataset (Task B: t1 -> t2).
    Pairs consecutive years of Sentinel-2 imagery with transition ground truth.
    """

    def __init__(
        self,
        chips_csv: Union[str, Path] = DEFAULT_CHIPS_CSV,
        s2_dir: Union[str, Path] = DEFAULT_S2_DIR,
        labels_dir: Union[str, Path] = DEFAULT_LABELS_DIR,
        split: str = "train",
        year_pairs: Optional[List[Tuple[int, int]]] = None,
        patch_size: Optional[int] = None,
        norm_mode: str = "standardize"
    ):
        self.chips_csv = Path(chips_csv)
        self.s2_dir = Path(s2_dir)
        self.labels_dir = Path(labels_dir)
        self.split = split
        self.patch_size = patch_size
        self.norm_mode = norm_mode
        self.year_pairs = year_pairs or [(y, y + 1) for y in range(2017, 2025)]

        df = pd.read_csv(self.chips_csv)
        if self.split:
            df = df[df["split"] == self.split].copy()

        self.samples = []
        for _, r in df.iterrows():
            cid = r["chip_id"]
            lbl_file = self.labels_dir / f"{cid}.tif"
            if not lbl_file.exists():
                continue

            for y1, y2 in self.year_pairs:
                p1_1 = self.s2_dir / str(y1) / f"{cid}.tif"
                p1_2 = self.s2_dir / f"{cid}_{y1}.tif"
                s2_1 = p1_1 if p1_1.exists() else (p1_2 if p1_2.exists() else None)

                p2_1 = self.s2_dir / str(y2) / f"{cid}.tif"
                p2_2 = self.s2_dir / f"{cid}_{y2}.tif"
                s2_2 = p2_1 if p2_1.exists() else (p2_2 if p2_2.exists() else None)

                if s2_1 and s2_2:
                    self.samples.append({
                        "chip_id": cid,
                        "stratum": r["stratum"],
                        "split": r["split"],
                        "year1": y1,
                        "year2": y2,
                        "s2_path1": s2_1,
                        "s2_path2": s2_2,
                        "label_path": lbl_file
                    })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Union[np.ndarray, "torch.Tensor", str, int]]:
        meta = self.samples[idx]
        y1, y2 = meta["year1"], meta["year2"]
        b_idx1 = y1 - 2016
        b_idx2 = y2 - 2016

        window = None
        if self.patch_size and self.patch_size < CHIP_SIZE:
            max_off = CHIP_SIZE - self.patch_size
            r_off = np.random.randint(0, max_off + 1)
            c_off = np.random.randint(0, max_off + 1)
            window = Window(col_off=c_off, row_off=r_off, width=self.patch_size, height=self.patch_size)

        with rasterio.open(meta["s2_path1"]) as s1:
            raw1 = s1.read(window=window).astype(np.float32)
        with rasterio.open(meta["s2_path2"]) as s2:
            raw2 = s2.read(window=window).astype(np.float32)

        with rasterio.open(meta["label_path"]) as lbl_src:
            lbl1 = lbl_src.read(b_idx1, window=window).astype(np.uint8)
            lbl2 = lbl_src.read(b_idx2, window=window).astype(np.uint8)

        refl1, nobs1 = raw1[:6], raw1[6]
        refl2, nobs2 = raw2[:6], raw2[6]

        norm1 = normalize_sentinel2(refl1, nobs1, norm_mode=self.norm_mode, include_nobs_feature=False)
        norm2 = normalize_sentinel2(refl2, nobs2, norm_mode=self.norm_mode, include_nobs_feature=False)
        diff = np.abs(norm2 - norm1)  # (6, H, W)

        features = np.concatenate([norm1, norm2, diff], axis=0).astype(np.float32)  # (18, H, W)

        # Newly built target: non-built at t1, built at t2
        target = np.zeros_like(lbl1, dtype=np.int64)
        is_newly_built = (lbl1 != BUILT_CLASS) & (lbl2 == BUILT_CLASS)
        target[is_newly_built] = 1

        # Ignore if either year has NoData (0), Clouds (10), or zero observations (n_obs == 0)
        invalid_mask = (
            (lbl1 == NODATA_CLASS) | (lbl2 == NODATA_CLASS) |
            (lbl1 == CLOUD_CLASS) | (lbl2 == CLOUD_CLASS) |
            (nobs1 == 0) | (nobs2 == 0)
        )
        target[invalid_mask] = IGNORE_INDEX
        valid_mask = (~invalid_mask).astype(np.float32)

        out = {
            "image": torch.from_numpy(features) if HAS_TORCH else features,
            "target": torch.from_numpy(target) if HAS_TORCH else target,
            "valid_mask": torch.from_numpy(valid_mask) if HAS_TORCH else valid_mask,
            "chip_id": meta["chip_id"],
            "year1": y1,
            "year2": y2
        }
        return out


def get_timeseries_dataloader(
    chips_csv: Union[str, Path] = DEFAULT_CHIPS_CSV,
    s2_dir: Union[str, Path] = DEFAULT_S2_DIR,
    labels_dir: Union[str, Path] = DEFAULT_LABELS_DIR,
    split: str = "train",
    batch_size: int = 2,
    patch_size: Optional[int] = None,
    norm_mode: str = "standardize",
    shuffle: bool = True,
    num_workers: int = 0
):
    """Factory creating PyTorch DataLoader (or Dataset if torch unavailable) for 9-year spatiotemporal time series."""
    ds = Sentinel2TimeSeriesDataset(
        chips_csv=chips_csv,
        s2_dir=s2_dir,
        labels_dir=labels_dir,
        split=split,
        patch_size=patch_size,
        norm_mode=norm_mode
    )
    if not HAS_TORCH:
        return ds

    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)

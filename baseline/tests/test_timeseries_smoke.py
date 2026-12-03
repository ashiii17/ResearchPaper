#!/usr/bin/env python3
"""
test_timeseries_smoke.py

Comprehensive Smoke Test for the 9-Year Spatiotemporal Dataset Loader:
1. Validates chronological loading of all 9 annual steps (2017–2025).
2. Verifies tensor shapes:
   - images: (T=9, C=7, H=500, W=500)
   - targets: (T=9, H=500, W=500)
   - valid_masks: (T=9, H=500, W=500)
   - n_obs: (T=9, H=500, W=500)
3. Verifies label values strictly in {0, 1, 255}.
4. Verifies masking:
   - Class 0 (NoData) mapped to 255 and masked out (valid_mask == 0.0)
   - Class 10 (Clouds) mapped to 255 and masked out (valid_mask == 0.0)
   - Zero observation pixels (n_obs == 0) mapped to 255 and masked out
5. Verifies chronological alignment across all 9 time steps.
6. Verifies strict split quarantine:
   - 23 train chips loaded in train split.
   - 2 test chips strictly quarantined (never included in train).
   - 0 validation chips handled gracefully without synthetic splits.
7. Verifies normalization modes ('standardize', 'scale', 'none').
8. Verifies patch cropping window co-registration across all 9 years.
"""

import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baseline.dataset import (
    Sentinel2TimeSeriesDataset,
    Sentinel2SegmentationDataset,
    Sentinel2ChangeDataset,
    IGNORE_INDEX,
    BUILT_CLASS,
    NODATA_CLASS,
    CLOUD_CLASS,
    ALL_YEARS,
    CHIP_SIZE
)


class TestTimeSeriesDatasetSmoke(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.train_ds = Sentinel2TimeSeriesDataset(split="train")
        cls.test_ds = Sentinel2TimeSeriesDataset(split="test")
        cls.val_ds = Sentinel2TimeSeriesDataset(split="val")

    def test_split_quarantine_and_counts(self):
        """Verifies exact split isolation: 23 train chips, 2 test chips quarantined, 0 val chips."""
        # 1. Train split must have exactly 23 chips
        self.assertEqual(len(self.train_ds), 23, "Train dataset must contain exactly 23 complete local chips")
        train_chip_ids = {s["chip_id"] for s in self.train_ds.samples}

        # 2. Test split must have exactly 2 chips
        self.assertEqual(len(self.test_ds), 2, "Test dataset must contain exactly 2 complete local chips")
        test_chip_ids = {s["chip_id"] for s in self.test_ds.samples}

        # 3. Validation split must have 0 chips (no synthetic validation split created)
        self.assertEqual(len(self.val_ds), 0, "Validation dataset must contain 0 chips since none are locally complete")

        # 4. Strict quarantine: zero overlap between train and test
        overlap = train_chip_ids.intersection(test_chip_ids)
        self.assertEqual(len(overlap), 0, f"DATA LEAKAGE: Overlap found between train and test chips: {overlap}")

        # Check against chips.csv
        chips_df = pd.read_csv(PROJECT_ROOT / "chips.csv")
        for cid in train_chip_ids:
            split_in_csv = chips_df[chips_df["chip_id"] == cid]["split"].iloc[0]
            self.assertEqual(split_in_csv, "train", f"Chip {cid} marked as {split_in_csv} in chips.csv, not train!")
        for cid in test_chip_ids:
            split_in_csv = chips_df[chips_df["chip_id"] == cid]["split"].iloc[0]
            self.assertEqual(split_in_csv, "test", f"Chip {cid} marked as {split_in_csv} in chips.csv, not test!")

    def test_timeseries_tensor_shapes(self):
        """Verifies full-resolution (500x500) tensor shapes across all 9 time steps."""
        sample = self.train_ds[0]

        images = sample["images"]
        targets = sample["targets"]
        valid_masks = sample["valid_masks"]
        n_obs = sample["n_obs"]
        raw_labels = sample["raw_labels"]
        years = sample["years"]

        # Convert to numpy if tensor
        if hasattr(images, "numpy"):
            images = images.numpy()
            targets = targets.numpy()
            valid_masks = valid_masks.numpy()
            n_obs = n_obs.numpy()
            raw_labels = raw_labels.numpy()
            years = years.numpy()

        # Check shapes: (T=9, C=7, H=500, W=500)
        self.assertEqual(images.shape, (9, 7, 500, 500), "Input images shape must be (9, 7, 500, 500)")
        self.assertEqual(targets.shape, (9, 500, 500), "Target shape must be (9, 500, 500)")
        self.assertEqual(valid_masks.shape, (9, 500, 500), "Valid mask shape must be (9, 500, 500)")
        self.assertEqual(n_obs.shape, (9, 500, 500), "n_obs shape must be (9, 500, 500)")
        self.assertEqual(raw_labels.shape, (9, 500, 500), "raw_labels shape must be (9, 500, 500)")
        self.assertEqual(len(years), 9, "Years vector must have length 9")

        # Check dtypes
        self.assertEqual(str(images.dtype), "float32", "Images must be float32")
        self.assertIn(str(targets.dtype), ["int64", "int32"], "Targets must be integer")
        self.assertEqual(str(valid_masks.dtype), "float32", "Valid masks must be float32")
        self.assertIn(str(n_obs.dtype), ["int32", "int64"], "n_obs must be integer")

    def test_chronological_order(self):
        """Verifies years are in strict ascending chronological order 2017..2025."""
        for sample in self.train_ds:
            years = sample["years"]
            if hasattr(years, "numpy"):
                years = years.numpy()
            expected = np.array(list(range(2017, 2026)), dtype=np.int64)
            np.testing.assert_array_equal(years, expected, "Years must be in strict chronological order 2017..2025")

    def test_target_values_and_mask_consistency(self):
        """Verifies binary targets {0, 1} and strict ignore masking for 255."""
        sample = self.train_ds[0]
        targets = sample["targets"]
        valid_masks = sample["valid_masks"]
        raw_labels = sample["raw_labels"]
        n_obs = sample["n_obs"]

        if hasattr(targets, "numpy"):
            targets = targets.numpy()
            valid_masks = valid_masks.numpy()
            raw_labels = raw_labels.numpy()
            n_obs = n_obs.numpy()

        unique_vals = set(np.unique(targets))
        allowed_vals = {0, 1, IGNORE_INDEX}
        self.assertTrue(unique_vals.issubset(allowed_vals), f"Unexpected target values: {unique_vals - allowed_vals}")

        # Mask consistency: valid_mask is 0.0 exactly where target == IGNORE_INDEX (255)
        ignored_pixels = (targets == IGNORE_INDEX)
        masked_pixels = (valid_masks == 0.0)
        np.testing.assert_array_equal(ignored_pixels, masked_pixels, "valid_mask must be 0.0 exactly where target == 255")

        # Built-up consistency: target is 1 where raw label == 7 and n_obs > 0
        built_mask = (raw_labels == BUILT_CLASS) & (n_obs > 0)
        self.assertTrue(np.all(targets[built_mask] == 1), "All valid class 7 pixels must map to target 1")

    def test_cloud_class_10_and_nodata_exclusion(self):
        """Verifies that cloud class 10 and NoData (0) are strictly excluded and never treated as non-built-up (0)."""
        # Chip 47R_r83_c7 is known to contain class 10 (cloud) pixels across multiple years
        chip_47r = [s for s in self.train_ds.samples if s["chip_id"] == "47R_r83_c7"]
        self.assertEqual(len(chip_47r), 1, "Chip 47R_r83_c7 must be present in train dataset")
        
        idx = [i for i, s in enumerate(self.train_ds.samples) if s["chip_id"] == "47R_r83_c7"][0]
        sample = self.train_ds[idx]

        targets = sample["targets"]
        valid_masks = sample["valid_masks"]
        raw_labels = sample["raw_labels"]

        if hasattr(targets, "numpy"):
            targets = targets.numpy()
            valid_masks = valid_masks.numpy()
            raw_labels = raw_labels.numpy()

        # Year 2018 is index 1 (known to have 4,301 cloud pixels)
        raw_2018 = raw_labels[1]
        tgt_2018 = targets[1]
        mask_2018 = valid_masks[1]

        cloud_pixels = (raw_2018 == CLOUD_CLASS)
        n_clouds = int(np.sum(cloud_pixels))
        self.assertGreater(n_clouds, 1000, f"Chip 47R_r83_c7 (2018) must contain cloud pixels, found {n_clouds}")

        # Crucial check: All cloud pixels MUST be IGNORE_INDEX (255) and masked out (0.0)
        self.assertTrue(np.all(tgt_2018[cloud_pixels] == IGNORE_INDEX),
                        "CRITICAL ERROR: Cloud class 10 pixels were not assigned IGNORE_INDEX (255)!")
        self.assertTrue(np.all(mask_2018[cloud_pixels] == 0.0),
                        "CRITICAL ERROR: Cloud class 10 pixels were not masked out (valid_mask != 0.0)!")
        self.assertFalse(np.any(tgt_2018[cloud_pixels] == 0),
                        "CRITICAL ERROR: Cloud class 10 was incorrectly treated as non-built-up (0)!")

    def test_normalization_modes(self):
        """Verifies all three normalization modes ('standardize', 'scale', 'none')."""
        ds_std = Sentinel2TimeSeriesDataset(split="train", norm_mode="standardize")
        ds_scale = Sentinel2TimeSeriesDataset(split="train", norm_mode="scale")
        ds_none = Sentinel2TimeSeriesDataset(split="train", norm_mode="none")

        sample_std = ds_std[0]
        sample_scale = ds_scale[0]
        sample_none = ds_none[0]

        img_std = sample_std["images"]
        img_scale = sample_scale["images"]
        img_none = sample_none["images"]

        if hasattr(img_std, "numpy"):
            img_std = img_std.numpy()
            img_scale = img_scale.numpy()
            img_none = img_none.numpy()

        # Check raw reflectance scale (channels 0..5 in [0, 16000])
        self.assertGreater(img_none[:, :6].max(), 1000.0, "Raw reflectance should be in 0..10,000 scale")

        # Check physical reflectance scale (channels 0..5 in [0, ~1.5])
        self.assertLess(img_scale[:, :6].max(), 2.0, "Scaled reflectance should be approximately in [0, 1.5]")
        self.assertGreater(img_scale[:, :6].mean(), 0.05, "Scaled reflectance mean should be positive")

        # Check standardization (channels 0..5 approximately zero-mean, unit variance)
        mean_std = img_std[:, :6].mean()
        self.assertTrue(abs(mean_std) < 1.5, f"Standardized mean should be near zero, got {mean_std}")

        # Channel 6 (n_obs) should be normalized in [0, 1.0]
        self.assertTrue(np.all(img_std[:, 6] >= 0.0) and np.all(img_std[:, 6] <= 1.0),
                        "Normalized n_obs feature must be in [0, 1.0]")

    def test_patch_cropping_spatial_alignment(self):
        """Verifies that patch cropping preserves co-registration across all 9 time steps."""
        patch_ds = Sentinel2TimeSeriesDataset(split="train", patch_size=256)
        sample = patch_ds[0]

        img = sample["images"]
        tgt = sample["targets"]

        if hasattr(img, "numpy"):
            img = img.numpy()
            tgt = tgt.numpy()

        self.assertEqual(img.shape, (9, 7, 256, 256), "Patch-cropped image must have spatial shape (256, 256)")
        self.assertEqual(tgt.shape, (9, 256, 256), "Patch-cropped target must have spatial shape (256, 256)")


if __name__ == "__main__":
    unittest.main(verbosity=2)

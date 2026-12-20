# SPDX-License-Identifier: MIT
"""Offline tests for mesh_inputs. Input sources are cited in mesh_inputs.py."""
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import mesh_inputs as meshes


ROOT = Path(__file__).resolve().parent


class TestPair(unittest.TestCase):
    def test_geometry_and_ids(self):
        for key, shape, valid_counts, changed in (
            ("306", (245, 389), ([0, 95305], [0, 95305]), 4468),
            ("343", (128, 336), ([15511, 15329, 12168], [15410, 27598]), 2497),
        ):
            with self.subTest(key=key):
                before, after = meshes.load_pair(key, ROOT)
                for i, (xyz, labels) in enumerate((before, after)):
                    self.assertEqual(xyz.shape, (*shape, 3))
                    self.assertEqual(labels.shape, shape)
                    self.assertEqual(xyz.dtype, np.float32)
                    self.assertEqual(labels.dtype, np.uint8)
                    self.assertTrue(xyz.flags.c_contiguous and labels.flags.c_contiguous)
                    self.assertTrue(np.all(xyz[labels == 0] == -1))
                    self.assertTrue(np.all(np.isfinite(xyz[labels != 0])))
                    self.assertEqual(np.bincount(labels.ravel()).tolist(), valid_counts[i])
                    self.assertEqual(hashlib.sha256(xyz.data).hexdigest(), meshes.XYZ_HASHES[key][i])
                self.assertEqual(np.any(before[0] != after[0], axis=-1).sum(), changed)
                self.assertFalse(np.shares_memory(before[1], after[1]))

    def test_seam_ownership(self):
        def read(winding):
            directory = ROOT / "raw/343" / f"w0{winding}_R5B2_z9500-11000.tifxyz"
            arr = []
            for name in "xyz":
                with Image.open(directory / f"{name}.tif") as img:
                    arr.append(np.array(img))
            return np.stack(arr, axis=-1)

        (old, ids), (new, joined_ids) = meshes.load_pair("343", ROOT)
        # Reconstruct the rigid canvas from the cited shifts without consulting metadata.
        a = np.full_like(old, -1)
        b = np.full_like(old, -1)
        a[1:118, 6:176] = read(47)[3:120, 96:266]
        b[:91, 171:336] = read(48)[32:123, 11:176]
        a_valid, b_valid = a[..., 2] > 0, b[..., 2] > 0
        self.assertEqual((a_valid & b_valid).sum(), 11)
        np.testing.assert_array_equal(ids, np.where(b_valid, 2, a_valid.astype(np.uint8)))
        np.testing.assert_array_equal(old, np.where(b_valid[..., None], b, a))
        np.testing.assert_array_equal(new[b_valid], b[b_valid])
        self.assertTrue(np.all(joined_ids[b_valid] == 1))

    def test_bounding_boxes(self):
        self.assertEqual(meshes.summary("306", ROOT)["box_yxyx_exclusive"], [114, 248, 170, 389])
        self.assertEqual(meshes.summary("343", ROOT)["box_yxyx_exclusive"], [1, 75, 97, 176])

    def test_reject_tampered_source_or_manifest(self):
        # Mock only reads. No fixture is modified.
        real_read = Path.read_bytes
        target = ROOT / "raw/306/carrier.npz"
        for key in ("sha256", "bytes"):
            records = json.loads(real_read(ROOT / "sources.json"))
            record = next(r for r in records if r["path"] == "raw/306/carrier.npz")
            record[key] = "0"*64 if key == "sha256" else record[key] - 1
            with patch.object(Path, "read_bytes", lambda p: json.dumps(records).encode()
                              if p.name == "sources.json" else real_read(p)):
                with self.assertRaisesRegex(ValueError, "Source mismatch"):
                    meshes.load_pair("306", ROOT)
        with patch.object(Path, "read_bytes", lambda p: b"bad" if p == target else real_read(p)):
            with self.assertRaisesRegex(ValueError, "Source mismatch"):
                meshes.load_pair("306", ROOT)

    def test_reject_wrong_geometry_and_invalid_keys(self):
        with patch.dict(meshes.XYZ_HASHES, {"343": ("0"*64, "0"*64)}):
            with self.assertRaisesRegex(ValueError, "geometry mismatch"):
                meshes.load_pair("343", ROOT)
        with self.assertRaises(ValueError):
            meshes.load_pair("../343", ROOT)


if __name__ == "__main__":
    unittest.main()

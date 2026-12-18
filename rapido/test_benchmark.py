"""Simulate incomplete runs in an isolated fixture."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from .benchmark import carry, sequence


class BenchmarkTest(unittest.TestCase):
    def test_schedule(self):
        spec = {"surfaces": [{"name": "a"}, {"name": "b"}]}
        runs = list(sequence(spec))
        self.assertEqual(len(set(runs)), 12)
        self.assertEqual([x[2] for x in runs[::2]],
                         ["reference", "metal", "metal", "reference", "reference", "metal"])

    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            old = Path(d)
            new = old / "fresh"
            new.mkdir()
            hashes = {}
            for name in ("a.tif", "a.tif.json"):
                (old / name).write_bytes(b"finished")
                hashes[name] = hashlib.sha256(b"finished").hexdigest()
            (old / "a.wall.json").write_text(json.dumps({"hashes": hashes}))
            (old / "b.tif").write_bytes(b"partial")
            self.assertEqual(carry(old, new, ["a", "b"]), {"a"})
            self.assertEqual((new / "a.tif").read_bytes(), b"finished")
            self.assertFalse((new / "b.tif").exists())
            self.assertEqual((old / "b.tif").read_bytes(), b"partial")
            (old / "a.tif").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                carry(old, new, ["a", "b"])

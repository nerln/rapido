import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from .benchmark import sequence
from .archive import transfer


class ArchiveTest(unittest.TestCase):
    def test_roundtrip(self):
        spec = {"surfaces": [{"name": "PHercA"}, {"name": "PHercB"}]}
        with TemporaryDirectory() as d:
            maps, zips, restored = [Path(d) / p for p in ("maps", "zips", "restored")]
            maps.mkdir()
            for name, i, mode in sequence(spec):
                stem = f"{name}.{i}.{mode}"
                hashes = {}
                for ext in (".tif", ".tif.json"):
                    f = maps / (stem + ext)
                    f.write_bytes((name + ext + mode).encode())
                    hashes[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
                (maps / (stem + ".wall.json")).write_text(json.dumps({"hashes": hashes}))
            transfer(spec, maps, zips, True)
            with ZipFile(zips / "PHercA.zip") as z:
                self.assertEqual(len(z.namelist()), 14)
            transfer(spec, restored, zips, False)
            for f in maps.iterdir():
                self.assertEqual(f.read_bytes(), (restored / f.name).read_bytes())
            with self.assertRaises(FileExistsError):
                transfer(spec, restored, zips, False)

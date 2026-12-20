# SPDX-License-Identifier: MIT
"""Synthetic tests for get_focus_example.py. No network: downloads are mocked.

    python -m unittest -v test_get_focus_example
"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import get_focus_example as gfe

BODIES = {name: f"synthetic {name}\n".encode() * (i + 1) for i, name in enumerate(gfe.FILES)}


def write_sources(folder, bodies=BODIES):
    rows = [{"path": "raw/306/carrier.npz", "url": "https://example.invalid/carrier.npz",
             "sha256": "0" * 64, "bytes": 1}]   # unrelated record, must be ignored
    rows += [{"path": gfe.LOCAL_PREFIX + name, "url": gfe.URL_PREFIX + name,
              "sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)}
             for name, body in bodies.items()]
    path = Path(folder) / "sources.json"
    path.write_text(json.dumps(rows))
    return path


class GetFocusExampleTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sources = write_sources(self.root)
        self.dest = self.root / "example"

    def test_downloads_and_verifies_the_four_pinned_files(self):
        fetch = mock.Mock(side_effect=lambda url, size: BODIES[url.rsplit("/", 1)[1]])
        folder = gfe.get(self.dest, self.sources, fetch)
        self.assertEqual(folder, self.dest / gfe.NAME)
        self.assertEqual([c.args[0] for c in fetch.call_args_list],
                         [gfe.URL_PREFIX + name for name in gfe.FILES])
        self.assertEqual(sorted(p.name for p in self.dest.iterdir()), [gfe.NAME])
        self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()}, BODIES)

    def test_hash_mismatch_writes_nothing(self):
        tampered = dict(BODIES, **{"z.tif": b"X" * len(BODIES["z.tif"])})
        fetch = mock.Mock(side_effect=lambda url, size: tampered[url.rsplit("/", 1)[1]])
        with self.assertRaisesRegex(gfe.Refused, "z.tif: SHA-256"):
            gfe.get(self.dest, self.sources, fetch)
        self.assertFalse(self.dest.exists())

    def test_wrong_size_or_existing_destination_is_refused(self):
        short = mock.Mock(side_effect=lambda url, size: b"short")
        with self.assertRaisesRegex(gfe.Refused, "pinned"):
            gfe.get(self.dest, self.sources, short)
        self.assertFalse(self.dest.exists())
        self.dest.mkdir()
        fetch = mock.Mock()
        with self.assertRaisesRegex(gfe.Refused, "already exists"):
            gfe.get(self.dest, self.sources, fetch)
        fetch.assert_not_called()
        self.assertEqual(list(self.dest.iterdir()), [])


if __name__ == "__main__":
    unittest.main()

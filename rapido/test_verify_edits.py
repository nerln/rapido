import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from .edit_archive import keys, pack, unpack
from .verify_edits import verify

SPEC = {"surfaces": [{"name": "PHercA"}, {"name": "PHercB"}]}
sha = lambda b: hashlib.sha256(b).hexdigest()


def build(d, vary=None):
    runs, report = [], dict(runs=[], surfaces=[])
    t = 0
    for name, items in keys(SPEC):
        for key, ext in items:
            t += 1
            tif = b"TIFF" + name.encode()
            rec = {"tiff_sha256": sha(tif), "cache_bytes": 1000 * int(key.split(".")[1] + "1")}
            if ".update" in key or ".box" in key:
                v = int(key.split(".")[1])
                if v:
                    p = (d / f"{name}.{v - 1}.update.tif{ext}").read_bytes()
                    rec.update(base_tiff_sha256=sha(tif), base_sidecar_sha256=sha(p))
            rb = json.dumps(rec).encode()
            wall = json.dumps(dict(seconds=float(t), input_sha256="x",
                                   hashes={key + ".tif": sha(tif), key + ".tif" + ext: sha(rb)})).encode()
            for s, b in ((".tif", tif), (".tif" + ext, rb), (".wall.json", wall)):
                (d / (key + s)).write_bytes(b)
            report["runs"].append(dict(key=key, tiff_sha256=sha(tif), receipt_sha256=sha(rb), wall_sha256=sha(wall),
                                       wall_seconds=float(t), tiff_file_bytes=len(tif), receipt_file_bytes=len(rb)))
    data = {x["key"]: x for x in report["runs"]}
    for name,_ in keys(SPEC):
        cases=[]
        for v in (1,2):
            prior=data[f"{name}.{v-1}.update"]
            savings=dict(prior_refresh_tiff_file_bytes=prior["tiff_file_bytes"],
                         prior_refresh_sidecar_bytes=prior["receipt_file_bytes"],
                         refresh_retained_bytes=prior["tiff_file_bytes"]+prior["receipt_file_bytes"],
                         prior_tilecache_cache_bytes=1000*int(str(v-1)+"1"))
            times={m:data[f"{name}.{v}.{m}"]["wall_seconds"] for m in ("fresh","cache","update","box")}
            ratios={m:times["fresh"]/times[m] for m in ("cache","update","box")}
            cases.append(dict(version=v,wall_seconds=times,full_over_method_wall_ratio=ratios,
                              agreement_with_full={m:{"identical":True} for m in ratios},
                              storage_before_update=savings))
        report['surfaces'].append(dict(name=name,cases=cases,initialization={"tilecache_vs_refresh_full":{"identical":True}}))
    return report


class VerifyEdits(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.d = Path(self.t.name)
        self.report = build(self.d)

    def tearDown(self):
        self.t.cleanup()

    def test_ok(self):
        lines = verify(self.d, SPEC, self.report)
        self.assertEqual(len(lines), 6)
        self.assertTrue(all("tiff-identical" in x for x in lines))

    def test_archive_roundtrip(self):
        with tempfile.TemporaryDirectory() as root:
            archive=Path(root)/"archives"
            restored=Path(root)/"restored"
            pack(self.d,archive,SPEC)
            unpack(restored,archive,SPEC)
            self.assertEqual(verify(restored,SPEC,self.report),verify(self.d,SPEC,self.report))

    def test_tampered_ratio_and_parity(self):
        item=self.report["surfaces"][0]
        item["initialization"]["tilecache_vs_refresh_full"]["identical"]=False
        with self.assertRaises(ValueError):
            verify(self.d,SPEC,self.report)
        item["initialization"]["tilecache_vs_refresh_full"]["identical"]=True
        item["cases"][0]["full_over_method_wall_ratio"]["box"] += 1
        with self.assertRaises(ValueError):
            verify(self.d,SPEC,self.report)

    def test_tampered_tiff(self):
        (self.d / "PHercA.0.update.tif").write_bytes(b"bad")
        with self.assertRaises(ValueError):
            verify(self.d, SPEC)

    def test_report_mismatch_and_extra_file(self):
        self.report["runs"][3]["wall_seconds"] += 1
        with self.assertRaises(ValueError):
            verify(self.d, SPEC, self.report)
        self.report["runs"][3]["wall_seconds"] -= 1
        (self.d / ".hidden").write_bytes(b"")
        with self.assertRaises(ValueError):
            verify(self.d, SPEC, self.report)


if __name__ == "__main__":
    unittest.main()

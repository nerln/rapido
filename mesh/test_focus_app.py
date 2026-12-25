# SPDX-License-Identifier: MIT
import base64
import hashlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock
from urllib.request import build_opener, ProxyHandler, Request

import numpy as np
from PIL import Image

from focus_app import Workspace, check_box, server


class Stub:
    """Focus and CT source in one. Returns numpy scalars, which INTERFACE allows."""
    def __init__(self):
        self.seen = {}

    def report(self):
        return dict(content=dict(self.seen), chunks=np.int64(len(self.seen)),
                    metadata_sha256="b"*64, network_bytes=np.int64(0))

    def plan(self, *args):
        tiles = [[np.int64(0), np.int64(0)]]
        return {"tiles": tiles, "keys": [np.str_("0/0/0")],
                "needed": [] if self.seen else [np.str_("0/0/0")],
                "missing": [] if self.seen else tiles}

    def read(self, x, y, w, h):
        keys = self.plan()["needed"]
        self.seen["0/0/0"] = "a"*64
        n = np.int64(len(keys))
        stats = dict(calls=n, hits=1-n, keys=keys, tiles=np.int64(1), empty=np.int64(0))
        data = np.fromfunction(lambda i,j: (i+2*j+x+y) % 256, (h,w)).astype("u1")
        return data, 255-data, stats


class CubeStub(Stub):
    """A compressed scan: one block, two cubes under the window, the second one empty in the scan's index."""
    cube = 64

    def plan(self, *args):
        plan = super().plan()
        both = [np.str_("0/0/0"), np.str_("0/0/1")]
        return dict(plan, cubes=both, needed_cubes=both if plan["needed"] else [])

    def read(self, x, y, w, h):
        cubes = self.plan()["needed_cubes"]
        ink, center, stats = super().read(x, y, w, h)
        return ink, center, dict(stats, cubes=cubes)


class CubeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.reader = CubeStub()
        self.ws = Workspace(self.reader, self.reader, np.ones((24,32),"u1"), "Fixture", self.root, 1)
        self.view = dict(x=91, y=81, w=384, h=384)

    def test_receipt_lists_cubes(self):
        first, again = self.ws.render(self.view), self.ws.render(self.view)
        self.assertEqual((first["chunks"],first["totalChunks"],again["chunks"]),(1,1,0))
        r = json.loads((self.root/"0000"/"receipt.json").read_bytes())
        self.assertEqual(r["plan"]["keys"],["0/0/0","0/0/1"])
        self.assertEqual(r["ct_sha256"],{"0/0/0":"a"*64})
        self.assertEqual(r["window_ct_not_loaded"],["0/0/1"])       # empty in the scan, so there is nothing to hash

    def test_a_block_of_budget_is_eight_cubes(self):
        self.ws.max_chunks = 0
        with self.assertRaisesRegex(ValueError,"budget"):
            self.ws.render(self.view)
        self.ws.max_chunks = 1
        self.reader.plan = lambda *a: dict(tiles=[[0,0]], keys=["0/0/0","0/0/1"], needed=["0/0/0","0/0/1"], missing=[[0,0]],
                                           cubes=[f"0/0/{n}" for n in range(9)], needed_cubes=[f"0/0/{n}" for n in range(9)])
        with self.assertRaisesRegex(ValueError,"budget"):
            self.ws.render(self.view)
        self.assertEqual(self.reader.seen,{})


class AppTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.reader = Stub()
        self.ws = Workspace(self.reader, self.reader, np.ones((24,32),"u1"), "Fixture", self.root, 1)
        self.view = dict(x=91, y=81, w=384, h=384)

    def test_bounds(self):
        self.assertEqual(check_box(dict(x=9, y=5, w=1, h=1),10,6),(9,5,1,1))
        for bad in [dict(self.view,w=0),dict(self.view,y=130),dict(self.view,x=True),
                    dict(self.view,x=1.5),dict(self.view,h=385),{},[],dict(self.view,z=0)]:
            with self.assertRaises(ValueError):
                self.ws.render(bad,True)
        self.assertEqual(self.ws.index,0)

    def test_limit(self):
        self.ws.max_chunks = 0
        with self.assertRaisesRegex(ValueError,"budget"):
            self.ws.render(self.view)
        self.assertEqual(self.reader.seen,{})

    def test_receipt(self):
        first = self.ws.render(self.view,True)
        self.assertEqual(first["totalChunks"],1)
        second = self.ws.render(self.view)
        self.assertEqual(second["calls"],0)
        self.assertEqual(second["chunks"],0)
        for tag in ("ink","ct"):
            url = first[tag]
            with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as im:
                data = np.asarray(im)
            p = self.root / "0000" / (tag+".tif")
            with Image.open(p) as im:
                self.assertTrue(np.array_equal(data,np.asarray(im)))
            receipt = json.loads((p.parent/"receipt.json").read_bytes())
            self.assertEqual(receipt["tiff_sha256"][tag],hashlib.sha256(p.read_bytes()).hexdigest())
            self.assertEqual(receipt["decoded"][tag]["decoded_sha256"],hashlib.sha256(data.tobytes()).hexdigest())
            self.assertEqual(receipt["decoded"][tag]["shape"],[384,384])

    def test_chain_and_cached_provenance(self):
        self.ws.previous = "c"*64
        self.ws.render(self.view)
        self.ws.render(self.view)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()),["0000","0001"])
        first, second = (self.root/n/"receipt.json" for n in ("0000","0001"))
        r0, r1 = (json.loads(p.read_bytes()) for p in (first, second))
        self.assertEqual((r0["index"],r0["view"]["label"],r1["index"]),(0,"View 0000",1))
        self.assertEqual(r0["previous_sha256"],"c"*64)
        self.assertEqual(r1["previous_sha256"],hashlib.sha256(first.read_bytes()).hexdigest())
        self.assertEqual(r1["ct_sha256"],{})                       # nothing fetched, all cached
        self.assertEqual(r1["window_ct_sha256"],{"0/0/0":"a"*64})  # but the window's blocks are recorded
        self.assertEqual(r1["plan"],{"tiles":[[0,0]],"keys":["0/0/0"]})

    def test_failed_write(self):
        with mock.patch("focus_app.os.fsync",side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                self.ws.render(self.view)
        self.assertEqual([p.name for p in self.root.iterdir()],["0000.failed"])
        self.ws.render(self.view)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()),["0000.failed","0001"])

    def test_no_overwrite(self):
        (self.root/"0000").mkdir()
        with self.assertRaises(FileExistsError):
            self.ws.render(self.view)
        self.assertEqual(list((self.root/"0000").iterdir()),[])

    def test_ui(self):
        httpd, url = server(self.ws)
        self.addCleanup(httpd.server_close)
        thr=threading.Thread(target=httpd.serve_forever,daemon=True)
        thr.start()
        self.addCleanup(thr.join)
        self.addCleanup(httpd.shutdown)
        opener=build_opener(ProxyHandler({}))
        with opener.open(url,timeout=10) as r:
            self.assertIn(b"Rapido",r.read())
        with opener.open(url+"state",timeout=10) as r:
            self.assertEqual(json.load(r)["subjects"][0]["w"],640)
        req=Request(url+"window",data=json.dumps(self.view).encode(),
                    headers={"Content-Type":"application/json","Origin":url.rsplit("/",2)[0]})
        with opener.open(req,timeout=10) as r:
            self.assertEqual(json.load(r)["calls"],1)

if __name__ == "__main__":
    unittest.main()

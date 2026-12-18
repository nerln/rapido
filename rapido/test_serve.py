"""Loopback HTTP boundary and editable offset round trips, without a GPU."""
from http.client import HTTPConnection
from threading import Thread
from types import SimpleNamespace
import io
import json
import unittest
from urllib.parse import urlsplit

import numpy as np
from PIL import Image

from .serve import Editor, Stale, encode, read_offsets, server


class TestServer(unittest.TestCase):
    def setUp(self):
        image = np.zeros((12, 14), dtype='u1')
        self.s = SimpleNamespace(
            image=image, offsets=image.astype('int16'), slab=np.zeros((17,12,14),dtype='u1'),
            undo_depth=0, cache_bytes=123, history_bytes=0, last_box=(0,0,12,14)
        )
        self.editor = Editor(self.s, 'sample', 'abc')

    def test_roundtrip(self):
        depth = np.arange(-80, 81, dtype='int16').reshape(7, 23)
        b = encode(depth, offsets_sha='abc')
        self.assertTrue(np.array_equal(depth, read_offsets(io.BytesIO(b), (7, 23), 'abc')))
        for shape, source in [((7, 24), 'abc'), ((7,23), 'def')]:
            with self.assertRaises(ValueError):
                read_offsets(io.BytesIO(b), shape, source)
        with self.assertRaises(ValueError):
            read_offsets(io.BytesIO(encode(depth+1, offsets_sha='abc')), depth.shape, 'abc')

    def test_change_and_export(self):
        def stamp(y,x,r,d):
            self.s.image[y,x] = 123
            self.s.undo_depth = 1
            return dict(calls=3,changed_pixels=1,outside_pixels=0)
        self.s.brush = stamp
        args = dict(y=4,x=7,radius=32,delta=-1,rev=0)
        resp = self.editor.change('brush', args)
        self.assertEqual((resp['revision'],resp['calls'],resp['undo_depth']), (1,3,1))
        self.assertEqual(int(self.editor.original.sum()), 0)
        with self.assertRaises(Stale):
            self.editor.change('brush', args)
        with self.assertRaises(Stale):
            self.editor.resource('map.png', 'v=0')
        for path in ('map.png', 'export.tif'):
            mime, data = self.editor.resource(path,'v=1')
            with Image.open(io.BytesIO(data)) as im:
                np.testing.assert_array_equal(np.asarray(im),self.s.image)
        data = self.editor.resource('changes.png','v=1')[1]
        with Image.open(io.BytesIO(data)) as im:
            a = np.asarray(im.convert('RGBA'))
        self.assertEqual(int(a[:,:,3].sum()),255)
        self.assertEqual(tuple(a[4,7]),(255,186,36,255))

    def test_session_resume_and_saturation(self):
        from concurrent.futures import ThreadPoolExecutor
        from .live import Session
        from .serve import raw_hash
        raw = np.random.default_rng(41).integers(0, 256, (28,384,384), dtype='u1')
        sha = raw_hash(raw)
        with ThreadPoolExecutor(1) as pool:
            def create():
                return Editor(Session(raw, lambda t: t[:,0,8].sigmoid(), pool, device="cpu", history=3),
                              "sample", sha)
            first = create()
            request = dict(rev=0,y=225,x=110,radius=1,delta=5)
            first.change('brush', request)
            noop = first.change('brush', dict(request, rev=1))
            self.assertIsNone(noop['last_box'])
            self.assertEqual((noop['undo_depth'], noop['calls']), (1,0))
            data = first.resource('offsets.png','v=2')[1]
            restored = create()
            restored.resume(read_offsets(io.BytesIO(data), (384,384), sha))
            self.assertEqual(restored.state()['undo_depth'], 0)
            np.testing.assert_array_equal(restored.session.image, first.session.image)
            for path, target in [('ct.png', first.session.slab[8]), ('original.png', first.original)]:
                data = restored.resource(path, 'v=1')[1]
                with Image.open(io.BytesIO(data)) as im:
                    np.testing.assert_array_equal(np.asarray(im),target)
            restored.change('brush',dict(request,rev=1,delta=-1))
            restored.change('undo',dict(rev=2))
            np.testing.assert_array_equal(restored.session.offsets, first.session.offsets)
            np.testing.assert_array_equal(restored.session.image, first.session.image)

    def test_live_patch_covers_changes_and_undo(self):
        from concurrent.futures import ThreadPoolExecutor
        from .live import Session
        raw = np.random.default_rng(42).integers(0, 256, (28,416,840), dtype="u1")
        with ThreadPoolExecutor(1) as pool:
            s = Session(raw, lambda t: t[:,0,8].sigmoid(), pool, device="cpu", history=3)
            e = Editor(s, "demo", "sample")
            for action, args in [("brush",dict(rev=0,y=78,x=24,radius=15,delta=4)),
                                 ("undo",dict(rev=1))]:
                views = {"map.png": s.image.copy(), "ct.png": s.slab[8].copy()}
                state = e.change(action, args)
                y,x,yy,xx = state["last_box"]
                self.assertLess(xx, 840)
                for key,target in [("map.png",s.image),("ct.png",s.slab[8])]:
                    patch = e.resource(key, f"v={e.revision}&patch=1")[1]
                    with Image.open(io.BytesIO(patch)) as im:
                        views[key][y:yy,x:xx] = np.asarray(im)
                    np.testing.assert_array_equal(views[key],target)

    def test_patch_matches_region(self):
        self.s.last_box = (2,3,7,9)
        self.s.image[3,4] = 192
        self.s.slab[8,4,5] = 23
        self.editor.changed[5,7] = True
        for path in ('map.png', 'ct.png', 'changes.png'):
            with Image.open(io.BytesIO(self.editor.resource(path,'v=0')[1])) as full:
                with Image.open(io.BytesIO(self.editor.resource(path,'v=0&patch=1')[1])) as patch:
                    np.testing.assert_array_equal(np.asarray(patch.convert("RGBA")),
                                                  np.asarray(full.convert("RGBA"))[2:7,3:9])
            with self.assertRaises(Stale):
                self.editor.resource(path, 'v=1&patch=1')
        with self.assertRaises(Stale):
            self.editor.resource('export.tif', 'v=0&patch=1')

    def test_guards(self):
        httpd, url = server(self.editor)
        u = urlsplit(url)
        thread = Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        def request(route, origin=None, host=None, args=None):
            h = {'Host':host or u.netloc, 'Content-Type':'application/json'}
            if origin:
                h['Origin'] = origin
            conn = HTTPConnection(u.hostname, u.port, timeout=5)
            try:
                conn.request('POST' if args else 'GET', route, json.dumps(args) if args else None, h)
                res = conn.getresponse()
                res.read()
                return res.status
            finally:
                conn.close()
        try:
            self.assertEqual(request(u.path+'state'),200)
            self.assertEqual(request(u.path+'state',host='other.invalid'),404)
            self.assertEqual(request('/state'),404)
            self.assertEqual(request(u.path+'../live.py?v=0'),404)
            q = dict(rev=0,y=4,x=7,radius=2,delta=0)
            self.assertEqual(request(u.path+'brush',args=q),403)
            self.assertEqual(request(u.path+'brush','https://other.invalid',args=q),403)
            origin = 'http://' + u.netloc
            self.assertEqual(request(u.path+'brush',origin,args=q),400)
            self.assertEqual(request(u.path+'brush',origin,args=dict(q,rev=4)),409)
            self.assertEqual(request(u.path+'brush',origin,args=dict(q,delta=True)),400)
            self.assertEqual(self.editor.revision,0)
        finally:
            httpd.shutdown()
            thread.join(5)
            httpd.server_close()

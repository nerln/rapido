"""Offline audit of the published PHerc0343 timing and gallery evidence."""
import base64
import csv
import hashlib
from html.parser import HTMLParser
import io
import json
from pathlib import Path
from statistics import median
import zipfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'evidence/timing'
F, C = BASE / 'focus', BASE / 'cli'
G = ROOT / 'figures/timing'


def need(ok, what):
    if not ok:
        raise ValueError(what)


def doc(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(a):
    return hashlib.sha256(a).hexdigest()


def pixels(data, size):
    with Image.open(io.BytesIO(data)) as im:
        need(im.mode == 'L' and im.size == size, 'image layout')
        return np.array(im)


class Gallery(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images = []

    def handle_starttag(self, tag, attrs):
        if tag == 'img':
            src = dict(attrs)['src']
            prefix = 'data:image/png;base64,'
            need(src.startswith(prefix), 'non-embedded image')
            self.images.append(base64.b64decode(src[len(prefix):], validate=True))


def references():
    with zipfile.ZipFile(ROOT / 'evidence/focus/references/343.zip') as archive:
        return [pixels(archive.read(f'343.{k}.tif'), (6720, 2560)) for k in ('after', 'ct1')]


def read_gallery(ink, ct):
    gal = Gallery()
    gal.feed((G / 'review.html').read_text(encoding='utf-8'))
    need(len(gal.images) == 73 and gal.images[0] == (G / 'timing.png').read_bytes(), 'gallery inventory')
    views = doc(F / 'machine.json')['views']
    old = doc(ROOT / 'evidence/focus/343.json')['rows']
    need(len(views) == len(old) == 19 and views[0] == views[-1], 'views')
    expected = []
    for i, (x, y, w, h) in enumerate(views[:18]):
        need([x, y, w, h] == [old[i][k] for k in ('x', 'y', 'w', 'h')], 'site')
        box = np.s_[y:y+h, x:x+w]
        a, b, d, heat = [pixels(buf, (w,h)) for buf in gal.images[1+4*i:5+4*i]]
        need(np.array_equal(a, ink[box]) and np.array_equal(a, b), 'whole/Focus pixels')
        delta = np.abs(a.astype(np.int16)-d)
        need(np.array_equal(heat, np.minimum(255, delta*8)), 'difference panel')
        expected.append((dict(A=digest(a), B=digest(b), C=digest(a), D=digest(d)),
                         digest(ct[box].tobytes()), [int((delta>0).sum()), int((delta>=8).sum()), int(delta.max())]))
    return views, expected + expected[:1]


def focus(ink, ct):
    for line in (F / 'frozen.sha256').read_text().splitlines():
        sha, name = line.split('  ', 1)
        p = ROOT / name[7:] if name.startswith('rapido/') else F / name
        need(p.resolve().is_relative_to(ROOT) and digest(p.read_bytes()) == sha, name)
    views, expected = read_gallery(ink, ct)
    scores = doc(F / 'results.json')
    with (F / 'requests.csv').open(newline='') as f:
        csv_rows = list(csv.DictReader(f))
    need(len(csv_rows) == 304, 'request count')
    clock = {}
    for mode in 'ABCD':
        points = []
        rec = scores['summary'][mode]
        for j in range(1,5):
            arm = doc(F / f'{j}{mode}.json')
            need(arm['tag'] == f'{j}{mode}' and len(arm['rows']) == 19, 'arm')
            last = 0
            totals = np.zeros(3, dtype=int)
            for i, row in enumerate(arm['rows']):
                hashes, center, delta = expected[i]
                need(row['ink'] == hashes[mode] and row['ct'] == center, 'raw output hash')
                need(row['xywh'] == views[i] and row['i'] == i and row['ns'] > last, 'order')
                counts = [row[k] for k in ('calls','hits','reads')]
                diag = delta if mode == 'D' else [0]*3
                fields = [mode,j,i+1,*views[i],row['ns'],row['ns']-last,*counts,0,*diag]
                need(list(csv_rows.pop(0).values()) == list(map(str, fields)), 'per-request record')
                if i < 18:
                    totals += counts
                last = row['ns']
            need(list(totals) == [rec[k] for k in ('calls','hits','reads')], 'counters')
            rows = arm['rows']
            points.append([rows[0]['ns']/1e9, rows[17]['ns']/1e9, (last-rows[17]['ns'])/1e9])
        for k, seconds in zip(('first','total','revisit'),zip(*points)):
            need(rec[k] == dict(seconds=list(seconds),low=min(seconds),high=max(seconds),
                                median=median(seconds)), 'elapsed summary')
            clock[mode,k] = seconds
        diffs = np.array([row[2] for row in expected[:18]]) * (mode=='D')
        need([rec[k] for k in ('mismatches','ge8','maximum')] ==
             [diffs[:,0].sum(),diffs[:,1].sum(),diffs[:,2].max()], 'error count')
        print(f"{mode} first {rec['first']['median']:.4f} s, total {rec['total']['median']:.4f} s, "
              f"{rec['calls']} calls, {rec['mismatches']:,} ink differences")
    for mode in 'ACD':
        for k in ('first','total'):
            a, b = clock[mode,k], clock['B',k]
            ratio = scores['ratios'][mode+'_over_B_'+k]
            need(ratio['paired'] == [x/y for x,y in zip(a,b)] and
                 ratio['medians'] == median(a)/median(b), 'timing ratios')
    print('Whole / Focus through 18 views', median(clock['A','total']) / median(clock['B','total']))


def cli(ink):
    rec = doc(C / 'receipt.json')
    for key, name in [('plan_sha256','PLAN.md'),('villa_manifest_sha256','sources.json'),('runtime_sha256','runtime.txt')]:
        need(digest((C / name).read_bytes()) == rec['sources'][key], name)
    saved = (C / '1A.tif').read_bytes()
    villa = pixels(saved, (6720,2560))
    need(rec['runs'][0]['tiff_sha256'] == digest(saved), 'Villa TIFF')
    delta = np.abs(ink.astype(np.int16)-villa)
    errors = dict(pixels=int(delta.size), mismatch_count=int((delta>0).sum()),
                  max_abs_u8=int(delta.max()), mae_u8=float(delta.mean()))
    times = {}
    for row, tag in zip(rec['runs'],['1A','1B','2B','2A'],strict=True):
        k = tag[-1]
        need(row['tag'] == tag and row['exit_code'] == 0 and row['walltime_ns'] > 0, 'CLI order')
        need(row['decoded_sha256'] == digest(villa if k=='A' else ink), 'CLI image')
        need(row['checkpoint_sha256'] == rec['reader_v3_sha256'], 'weights')
        if k == 'B':
            need(doc(C / (tag+'.tif.json'))['decoded_sha256'] == digest(ink), 'CLI receipt')
        times[tag] = row['walltime_ns']
    for i in [1,2]:
        pair = rec['pairs'][i-1]
        need(pair['A_vs_B'] == errors and pair['villa_over_rapido'] ==
             times[f'{i}A']/times[f'{i}B'], 'paired result')
    ratio = (times['1A']+times['2A'])/(times['1B']+times['2B'])
    need(ratio == rec['total_villa_over_rapido'], 'aggregate ratio')
    print('Whole-map CLI Villa / Rapido', ratio, errors)


if __name__ == '__main__':
    reference, middle = references()
    focus(reference, middle)
    cli(reference)

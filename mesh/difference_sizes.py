"""Descriptive audit of saved prediction changes, separate from the benchmark gates."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image


def measure(root, key):
    score = json.loads((root / 'score.json').read_bytes())
    report = (root / f'{key}.json').read_bytes()
    if hashlib.sha256(report).hexdigest() != score['reports'][f'{key}.json']:
        raise ValueError('report checksum')
    r = json.loads(report)
    if r['diff']['map_mismatch'] or r['diff']['slab_mismatch']:
        raise ValueError('requires exact update')
    def image(tag):
        p = root / f'{key}.{tag}.tif'
        if hashlib.sha256(p.read_bytes()).hexdigest() != r['tiffs'][p.name]:
            raise ValueError('file checksum')
        with Image.open(p) as im:
            return np.array(im)
    before, after = image('before'), image('after')
    outside = image('input') == 0
    delta = np.abs(np.subtract(after, before, dtype=np.int16))
    def counts(mask):
        return dict(all=int(mask.sum()), outside=int((mask & outside).sum()))
    result = {f'at_least_{n}': counts(delta>=n) for n in (1, 2, 8, 32)}
    result['crosses_128'] = counts((before>=128) != (after>=128))
    if result['at_least_1'] != dict(all=r['diff']['changed_pixels'], outside=r['diff']['outside_pixels']):
        raise ValueError('masks disagree')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    folder = parser.parse_args().run
    print(json.dumps({key: measure(folder, key) for key in ('306','343')}, indent=2))

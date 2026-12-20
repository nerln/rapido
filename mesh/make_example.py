"""Write a small artificial level-0 volume and three registered tifxyz exports."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image


def write(root):
    root.mkdir(exist_ok=False)
    ct = root / 'volume.zarr' / '0'
    ct.mkdir(parents=True)
    spec = dict(zarr_format=2, shape=[128, 512, 640], chunks=[128]*3, order='C',
                dtype='|u1', fill_value=0, compressor=None, filters=None, dimension_separator='/')
    (ct / '.zarray').write_text(json.dumps(spec))
    rng = np.random.default_rng(202612)
    for y in range(4):
        folder = ct / '0' / str(y)
        folder.mkdir(parents=True)
        for x in range(5):
            block = rng.integers(10, 56, size=(128, 128, 128), dtype=np.uint8)
            block[59:65] += 65
            block[61:64, ::7] += 60
            block.tofile(folder / str(x))
    i, j = np.indices((24, 31), dtype=np.float32)
    xyz = np.stack((20+20*j, 20+20*i, 62 + 1.5*np.sin(j/4)), -1)
    for step in (0, 1, 2):
        mesh = root / f'v{step}.tifxyz'
        mesh.mkdir()
        (mesh / 'meta.json').write_text(json.dumps(dict(format='tifxyz', scale=[0.05, 0.05])))
        if step == 1:
            xyz[6:10, 3:6, 2] += 4
        if step == 2:
            xyz[15:18, 26:29] = -1
        for axis, name in enumerate('xyz'):
            Image.fromarray(np.ascontiguousarray(xyz[..., axis])).save(mesh / (name+'.tif'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest', type=Path)
    write(parser.parse_args().dest)

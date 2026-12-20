"""Prepare and verify a single-chart growth example using the PHerc0343 replay data."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from mesh_inputs import JOIN, load_pair


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(source, output):
    (xyz, ids), _ = load_pair('343', source)
    first = np.where((ids == 1)[...,None], xyz, np.float32(-1))
    output.mkdir()
    for i,axis in enumerate('xyz'):
        Image.fromarray(np.ascontiguousarray(first[...,i])).save(output / (axis+'.tif'))
    meta = dict(format='tifxyz',type='seg',scale=[0.05,0.05])
    (output/'meta.json').write_text(json.dumps(meta))
    print(source/'raw'/'343'/JOIN)


def check(folder, evidence):
    path = evidence/'343.json'
    if sha(path) != json.loads((evidence/'score.json').read_bytes())['reports']['343.json']:
        raise ValueError('reference report checksum')
    ref = json.loads(path.read_bytes())
    if {p.name for p in folder.iterdir() if p.name != '.DS_Store'} != {'0000','0001','0002'}:
        raise ValueError('expected exactly three revisions')
    history = []
    for i in range(3):
        base = folder/f'{i:04d}'
        raw = base/'report.json'
        rep = json.loads(raw.read_bytes())
        out = base/'map.tif'
        with Image.open(out) as im:
            if im.mode != 'L' or list(im.size[::-1]) != ref['pixel_shape']:
                raise ValueError('map format')
            digest = hashlib.sha256(np.asarray(im).tobytes()).hexdigest()
        if not (rep['ok'] and rep['index']==i and rep['checkpoint_sha256']==ref['checkpoint']
                and sha(out)==rep['outputs']['map.tif']['sha256'] and digest==rep['checksums']['image']):
            raise ValueError('report and TIFF disagree')
        if rep['options']['check'] or not rep['options']['hash_ct'] or digest!=rep['outputs']['map.tif']['decoded_sha256']:
            raise ValueError('expected standard incremental session and matching export')
        if not i:
            if rep['previous'] is not None:
                raise ValueError('unexpected prior state')
            here = Path(__file__).resolve().parent
            for name in ('mesh_session.py','mesh/mesh_pair.py','mesh/layout.py','mesh/mesh_ink.py',
                         'mesh/mesh_render.py','mesh/mesh_render.dylib','rapido/infer.py','rapido/reader.py'):
                local = here if name == 'mesh_session.py' else here.parent
                if rep['code_sha256'][name]!=sha(local/name):
                    raise ValueError('session software changed')
        if i and (rep['previous']['report_sha256'] != history[-1]['report_sha256']
                  or rep['checksums']!=ref['checksums']['full']):
            raise ValueError('state chain, sampled bytes or final prediction differ from recorded reference')
        history.append(dict(index=i, report_sha256=sha(raw), checksums=rep['checksums'],
                            chunks_added=rep['ct']['chunks_new'], tiles=rep['tiles'], pixels=rep['pixels']))
    if not (history[0]['checksums']['image']!=history[1]['checksums']['image']
            and history[1]['chunks_added']>0 and history[1]['tiles']['calls']>0
            and history[2]['tiles']['calls']==history[2]['tiles']['invalidated']==history[2]['chunks_added']==0):
        raise ValueError('expected growth then identical reload')
    print(json.dumps(history,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare','check'])
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(Path.cwd(),args.folder)
    else:
        check(args.folder, Path(__file__).resolve().parents[1]/'evidence'/'mesh')

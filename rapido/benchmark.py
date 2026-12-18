"""One serial benchmark. Run from the repository root."""
import argparse
import hashlib
import json
import sys
import shutil
import subprocess
from pathlib import Path
from time import perf_counter


def sequence(spec):
    for i in range(3):
        for j,s in enumerate(spec['surfaces']):
            order=['reference','metal']
            if (i+j)%2:
                order.reverse()
            for mode in order:
                yield s['name'],i+1,mode


def carry(previous, folder, keys):
    """Keep the original folder intact. Reuse exactly the completed prefix."""
    completed = set()
    interrupted = False
    for key in keys:
        wall = previous / (key + '.wall.json')
        files = [previous / (key + tail) for tail in ('.tif', '.tif.json')]
        if interrupted and any(p.exists() for p in [wall, *files]):
            raise ValueError('non-prefix results in the interrupted benchmark')
        if not wall.exists():
            interrupted = True
            continue
        record = json.loads(wall.read_text())
        if record['hashes'] != {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}:
            raise ValueError('invalid completed run ' + key)
        for p in [wall, *files]:
            shutil.copyfile(p, folder / p.name)
        completed.add(key)
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('source', 'checkpoint', 'folder'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--resume-from', type=Path)
    args = parser.parse_args()
    source, ck, folder = args.source, args.checkpoint, args.folder
    spec=json.loads(Path('protocol-rapido.json').read_text())
    folder.mkdir(exist_ok=False)
    keys = [f'{name}.{i}.{mode}' for name, i, mode in sequence(spec)]
    done = carry(args.resume_from, folder, keys) if args.resume_from else set()
    for name,i,mode in sequence(spec):
        key=f'{name}.{i}.{mode}'
        if key in done:
            continue
        dest=folder/(key+'.tif')
        argv=[sys.executable,'-m','rapido.infer',str(source/(name+'.zarr')),str(ck),str(dest)]
        if mode=='reference':
            argv.append('--reference')
        print('start',key,flush=True)
        t=perf_counter()
        subprocess.run(argv,check=True)
        elapsed=perf_counter()-t
        paths=[dest,Path(str(dest)+'.json')]
        with (folder/(key+'.wall.json')).open('x') as out:
            json.dump(dict(seconds=elapsed,hashes={v.name:hashlib.sha256(v.read_bytes()).hexdigest() for v in paths}),out)
        print('complete', key,flush=True)


if __name__=='__main__':
    main()

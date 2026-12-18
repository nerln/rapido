"""Reproduce the complete-surface edit workload. Run from the repository root."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import zarr

from .infer import sha256_file
from .refresh import versions

PROTOCOL = Path("protocol-refresh.json")
RECEIPT = {"fresh": ".json", "update": ".refresh.json", "box": ".refresh.json", "cache": ".cache.json"}
MOD = {"fresh": "infer", "update": "refresh", "box": "refresh", "cache": "tilecache"}


def dump(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def schedule(spec):
    orders = (("fresh", "update", "cache", "box"), ("box", "cache", "update", "fresh"),
              ("update", "box", "fresh", "cache"), ("cache", "fresh", "box", "update"))
    for v in range(3):
        for j, surf in enumerate(spec["surfaces"]):
            if v == 0:
                order = ("update", "cache") if not j else ("cache", "update")
            else:
                order = orders[(v-1)*2+j]
            for m in order:
                yield surf["name"], v, m


def choose(vol):
    h, w = vol.shape[-2:]
    occupied = vol[6:23].any(0)
    pts = [(y+64,x+64) for y in range(0,h-127,128) for x in range(0,w-127,128)
           if occupied[y:y+128,x:x+128].sum() >= 8192]
    targets = [(50,50,2),(25,22,3),(75,78,-2)]
    out = []
    for row,col,k in targets:
        _,y,x = min(((100*y-row*h)**2+(100*x-col*w)**2, y, x) for y,x in pts)
        out.append((y,x,k))
    if len(set(p[:2] for p in out)) != 3:
        raise ValueError("distinct edits required")
    return out


def revise(vol, pts):
    result = vol.copy()
    yy,xx = np.ogrid[-64:64,-64:64]
    for y,x,k in pts:
        depth = np.sign(k)*np.floor(.5+abs(k)*np.maximum(0,1-(yy**2+xx**2)/4096)).astype(int)
        area = np.s_[:,y-64:y+64,x-64:x+64]
        dst, src = result[area], vol[area]
        for j in range(6,23):
            dst[j] = src[j+depth,yy+64,xx+64]
    return result


def filelist(z):
    return {str(p.relative_to(z/"0")):sha256_file(p) for p in sorted((z/"0").rglob("*")) if p.is_file()}


def load(z):
    return zarr.open_group(str(z), mode="r")["0"][:]


def checksum(volume):
    return hashlib.sha256(np.ascontiguousarray(volume).data).hexdigest()


def prepare(src, work, spec):
    inputs = {}
    for surf in spec["surfaces"]:
        name = surf["name"]
        raw = src/(name+".zarr")
        inventory = json.loads((Path("manifests")/(name+".json")).read_text())["files"]
        if filelist(raw) != inventory:
            raise ValueError(name+" input files disagree with public inventory")
        vol = load(raw)
        if list(vol.shape) != surf["shape"] or vol.dtype != np.uint8:
            raise ValueError("wrong shape or dtype")
        pts = choose(vol)
        print("edit locations", name, pts, flush=True)
        for v in range(3):
            key = f"{name}.{v}"
            zpath = raw
            data = vol
            if v:
                data = revise(vol, pts[:1] if v==1 else pts)
                zpath = work/(key+".zarr")
                g = zarr.open_group(str(zpath), mode="w-", zarr_format=2)
                g.create_array("0", data=data, chunks=(28,128,128), compressor=None)
                if checksum(load(zpath)) != checksum(data):
                    raise ValueError("Zarr roundtrip")
            inputs[key] = dict(sha256=checksum(data), points=pts[:(0,1,3)[v]])
            del data
    dump(work/"inputs.json", inputs)
    return inputs


def run(src, ck, work):
    spec = json.loads(PROTOCOL.read_text())
    if sha256_file(ck) != spec["sha256"] or sha256_file("protocol-rapido.json") != spec["parent"]:
        raise ValueError("wrong model or parent")
    work.mkdir(exist_ok=False)
    inputs = prepare(src, work, spec)
    folder = work/"outputs"
    folder.mkdir()
    dump(work/"environment.json", dict(versions=versions(), protocol=sha256_file(PROTOCOL),
         code={p.name:sha256_file(p) for p in Path("rapido").glob("*.py") if p.stem in
               ("reader","normalize","infer","metal","refresh","tilecache","refresh_bench","refresh_score")}))
    for name,v,mode in schedule(spec):
        key = f"{name}.{v}.{mode}"
        zpath = src/(name+".zarr") if not v else work/f"{name}.{v}.zarr"
        dest = folder/(key+".tif")
        argv = [sys.executable,"-m","rapido."+MOD[mode],str(zpath),str(ck),str(dest)]
        if mode=="cache":
            argv += ["--cache",str(work/(name+".cache"))]
        if v and mode in ("update","box"):
            argv += ["--base",str(folder/f"{name}.{v-1}.update.tif")]
            if mode=="box":
                argv.append("--box")
        print("start",key,flush=True)
        start = perf_counter()
        subprocess.run(argv,check=True)
        elapsed = perf_counter()-start
        paths = (dest, Path(str(dest)+RECEIPT[mode]))
        dump(folder/(key+".wall.json"), dict(seconds=elapsed,input_sha256=inputs[f"{name}.{v}"]["sha256"],
             hashes={p.name:sha256_file(p) for p in paths}))
        print("complete",key,flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data",type=Path)
    ap.add_argument("checkpoint",type=Path)
    ap.add_argument("work",type=Path)
    a = ap.parse_args()
    run(a.data,a.checkpoint,a.work)

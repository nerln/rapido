"""Lossless archive of full and incremental TIFFs, including benchmark receipts."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED


def keys(spec):
    for surface in spec["surfaces"]:
        name = surface["name"]
        if not name.startswith("PHerc") or not name.replace("-", "").isalnum():
            raise ValueError("unexpected surface name")
        items = []
        for v in range(3):
            for mode in ("update", "cache") if not v else ("update", "cache", "box", "fresh"):
                ext = {"update":".refresh.json", "box":".refresh.json",
                       "cache":".cache.json", "fresh":".json"}[mode]
                items.append((f"{name}.{v}.{mode}", ext))
        yield name, items


def check(fingerprint, data):
    if hashlib.sha256(data).hexdigest() != fingerprint:
        raise ValueError("file hash mismatch")


def pack(maps, dest, spec):
    dest.mkdir(parents=True, exist_ok=False)
    for name, items in keys(spec):
        stored = set()
        with ZipFile(dest/(name+".zip"),"x") as z:
            for key,ext in items:
                wall = key+".wall.json"
                body = (maps/wall).read_bytes()
                z.writestr(ZipInfo(wall),body,compress_type=ZIP_DEFLATED)
                hashes = json.loads(body)["hashes"]
                for filename in (key+".tif",key+".tif"+ext):
                    payload = (maps/filename).read_bytes()
                    check(hashes[filename],payload)
                    entry = hashes[filename]+".tif" if filename.endswith(".tif") else filename
                    if entry not in stored:
                        z.writestr(ZipInfo(entry),payload,compress_type=ZIP_DEFLATED)
                        stored.add(entry)


def unpack(maps, dest, spec):
    maps.mkdir(exist_ok=False)
    def write(name,data):
        with (maps/name).open("xb") as f:
            f.write(data)
    for name,items in keys(spec):
        with ZipFile(dest/(name+".zip")) as z:
            if any(info.file_size>32_000_000 for info in z.infolist()):
                raise ValueError("unexpected archive member size")
            for key,ext in items:
                wall = key+".wall.json"
                body = z.read(wall)
                hashes = json.loads(body)["hashes"]
                for filename in (key+".tif",key+".tif"+ext):
                    entry = hashes[filename]+".tif" if filename.endswith(".tif") else filename
                    payload = z.read(entry)
                    check(hashes[filename],payload)
                    write(filename,payload)
                write(wall,body)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("maps",type=Path)
    p.add_argument("--archives",type=Path,default=Path("evidence/refresh/archives"))
    p.add_argument("--pack",action="store_true")
    args=p.parse_args()
    (pack if args.pack else unpack)(args.maps,args.archives,json.loads(Path("protocol-refresh.json").read_text()))

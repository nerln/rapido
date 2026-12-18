"""Lossless copies of the benchmark artifacts, one ZIP per scroll.

pack reads a completed benchmark. unpack restores a fresh directory in
protocol order without running the network or changing any measured values.
The TIFF bytes are stored once per SHA-256 inside each ZIP.
"""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .benchmark import sequence


def transfer(spec, maps, archives, pack):
    (archives if pack else maps).mkdir(exist_ok=False)
    seen = set()
    for name, run, mode in sequence(spec):
        key = f"{name}.{run}.{mode}"
        tif = key + ".tif"
        receipt = tif + ".json"
        wall = key + ".wall.json"
        if Path(name).name != name or not name.startswith("PHerc"):
            raise ValueError("unexpected segment name")
        path = archives / (name + ".zip")
        with ZipFile(path, ("a" if path.exists() else "x") if pack else "r",
                     compression=ZIP_DEFLATED) as z:
            def read(filename):
                if pack:
                    return (maps / filename).read_bytes()
                if z.getinfo(filename).file_size > 32_000_000:
                    raise ValueError("unexpected member size")
                return z.read(filename)

            raw = read(wall)
            hashes = json.loads(raw)["hashes"]
            if set(hashes) != {tif, receipt}:
                raise ValueError("invalid wall record")
            blob = hashes[tif] + ".tif"
            data = [(tif, blob, read(tif if pack else blob)), (receipt, receipt, read(receipt))]
            for original, _, b in data:
                if hashlib.sha256(b).hexdigest() != hashes[original]:
                    raise ValueError("hash mismatch for " + original)
            for original, member, b in data + [(wall, wall, raw)]:
                if pack:
                    if (name, member) not in seen:
                        z.writestr(ZipInfo(member), b, compress_type=ZIP_DEFLATED)
                        seen.add((name, member))
                else:
                    with (maps / original).open("xb") as out:
                        out.write(b)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("maps", type=Path)
    p.add_argument("--archives", type=Path, default=Path("evidence/archives"))
    p.add_argument("--pack", action="store_true", help="create archives from MAPS")
    a = p.parse_args()
    transfer(json.loads(Path("protocol-rapido.json").read_text()), a.maps, a.archives, a.pack)

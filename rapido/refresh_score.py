# SPDX-License-Identifier: MIT
"""Verify the complete refresh benchmark and score it once, as frozen in protocol-refresh.json.

    python -m rapido.refresh_score DATA WORK OUT.json      (run from the repository root)

DATA holds the public <surface>.zarr inputs, WORK is the rapido.refresh_bench work directory.
Read-only except OUT.json, which is created exclusively. Any verification failure raises before
scoring (nothing is written). One surface and one version are held in memory at a time.

Verified: protocol and parent hashes; code hashes in environment.json against disk; the exact set of
20 runs in schedule order (wall/TIFF/receipt modification times), wall hashes of every TIFF and
receipt; checkpoint hash in every receipt; decoded Zarr SHA-256 of all six inputs after the benchmark,
the public inventory of v0, edit locations and that inputs change only inside the edit cells and only
in layers 6..22; refresh sidecar self-checksum, binding (code, weights, shape, versions), manifest
against the input, base links to the previous refresh TIFF and sidecar; mode, shape and every tile
count recomputed from the inputs and manifests; tile-cache byte accounting and the final cache
directory against its files; every TIFF decodes with PIL to uint8 'L' of the surface shape.

Gates (protocol "pass"; nothing else): every map byte-identical to its full calculation (v0: tile
cache vs refresh full; v1, v2: update, box and cache vs rapido.infer); every one of the four changes
alters >= 1 output byte (fresh vs previous full map); refresh update whole-process wall ratio
full/update >= 3; update forward calls <= 25% of full forward calls on nonempty tiles; prior refresh
TIFF file bytes + prior sidecar bytes <= 25% of the prior tile-cache bytes. All else is descriptive.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from . import refresh
from .infer import TILE, STRIDE, Z0, Z1, sha256_file
from .refresh_bench import PROTOCOL, RECEIPT, schedule, choose, filelist
from .tilecache import _PAYLOAD, _DIGEST

FORMAT = "rapido.refresh_score/1"
ENTRY = _PAYLOAD + _DIGEST
METHODS = ("fresh", "update", "box", "cache")
CODE = ("reader", "normalize", "infer", "metal", "refresh", "tilecache", "refresh_bench", "refresh_score")
SPEED = 3          # update must be >= 3x faster (whole-process wall time)
SHARE = 4          # <= 1/SHARE = 25% of full forward calls and of prior cache bytes
THRESHOLD = 128    # binary flips reported at uint8 >= 128 (descriptive)


class Invalid(RuntimeError):
    """The benchmark record is incomplete or inconsistent; no score."""


def need(cond, msg):
    if not cond:
        raise Invalid(msg)


def sha(b):
    return hashlib.sha256(b).hexdigest()


# ---- pure scoring (unit tested) ----------------------------------------------------------------

def speed_ratio(full_s, update_s):
    need(full_s > 0 and update_s > 0, "wall seconds must be positive")
    return full_s / update_s


def speed_ok(full_s, update_s):
    return speed_ratio(full_s, update_s) >= SPEED


def share_ok(part, whole):
    """part <= 25% of whole, exact on integers."""
    return SHARE * int(part) <= int(whole)


def flips(prev, cur, t=THRESHOLD):
    return int(np.count_nonzero((prev >= t) != (cur >= t)))


def changes(prev, cur, changed_input):
    d = prev != cur
    return dict(changed_pixels=int(np.count_nonzero(d)), flips_at_128=flips(prev, cur),
                changed_outside_input_edit=int(np.count_nonzero(d & ~changed_input)))


def agreement(ref, img):
    d = ref != img
    n = int(np.count_nonzero(d))
    m = int(np.abs(ref.astype(np.int16) - img.astype(np.int16)).max()) if n else 0
    return dict(identical=n == 0, differing_pixels=n, max_abs_difference=m)


def case_gates(full_s, update_s, full_calls, update_calls, retained_bytes, prior_cache_bytes,
               identical, changed_pixels):
    return dict(identical_to_full=bool(identical), output_changed=changed_pixels > 0,
                speed_3x=speed_ok(full_s, update_s),
                forward_calls_le_25pct=share_ok(update_calls, full_calls),
                storage_le_25pct=share_ok(retained_bytes, prior_cache_bytes))


def verdict(gate_dicts):
    return "PASS" if all(all(g.values()) for g in gate_dicts) else "STOP"


def edit_area(points, h, w):
    a = np.zeros((h, w), bool)
    for y, x, _ in points:
        a[max(0, y - 64):y + 64, max(0, x - 64):x + 64] = True
    return a


# ---- inputs ------------------------------------------------------------------------------------

def open_array(z):
    import zarr
    return zarr.open_group(str(z), mode="r")["0"]


def inspect_volume(z, shape, with_points):
    """Decoded SHA-256, slab manifest, nonempty flag per tile (and edit points for v0)."""
    arr = open_array(z)
    need(list(arr.shape) == shape and arr.dtype == np.uint8, f"{z.name}: wrong shape or dtype")
    vol = arr[:]
    out = dict(sha256=sha(np.ascontiguousarray(vol).data))
    slab = vol[Z0:Z1]
    out["manifest"] = refresh.manifest(slab)
    out["nonempty"] = {t: bool(slab[:, t[0]:t[0] + TILE, t[1]:t[1] + TILE].any())
                       for t in refresh.tiles(*shape[1:])}
    if with_points:
        out["points"] = [list(p) for p in choose(vol)]
    del vol, slab
    return out


def input_change(prev_z, cur_z, h, w):
    """(bool HxW: any of layers 6..22 changed, changed voxels outside layers 6..22)."""
    a, b = open_array(prev_z), open_array(cur_z)
    step = max(a.chunks[1], b.chunks[1], 128)
    used, other = np.zeros((h, w), bool), 0
    for y in range(0, h, step):
        d = a[:, y:y + step] != b[:, y:y + step]
        used[y:y + step] = d[Z0:Z1].any(0)
        other += int(np.count_nonzero(d[:Z0]) + np.count_nonzero(d[Z1:]))
    return used, other


def load_map(path, h, w):
    from PIL import Image
    with Image.open(path) as im:
        need(im.mode == "L", f"{Path(path).name}: PIL mode {im.mode}, expected L")
        img = np.array(im)
    need(img.dtype == np.uint8 and img.shape == (h, w), f"{Path(path).name}: not uint8 {h}x{w}")
    return img


# ---- record ------------------------------------------------------------------------------------

def check_environment(work):
    env = json.loads((work / "environment.json").read_text())
    need(set(env) == {"versions", "protocol", "code"}, "environment.json keys")
    need(env["protocol"] == sha256_file(PROTOCOL), "protocol changed since benchmark")
    need(set(env["code"]) == {n + ".py" for n in CODE}, "environment code inventory incomplete")
    here = Path(__file__).resolve().parent
    for n, h in env["code"].items():
        need(sha256_file(here / n) == h, f"{n} differs from the benchmarked code")
    need(refresh.code_fingerprint() == {n: env["code"][n] for n in refresh.SOURCES}, "refresh sources")
    return env


def run_files(folder, name, v, m):
    key = f"{name}.{v}.{m}"
    tif = folder / (key + ".tif")
    return key, tif, Path(str(tif) + RECEIPT[m]), folder / (key + ".wall.json")


def check_runs(work, spec, inputs):
    folder = work / "outputs"
    plan = list(schedule(spec))
    need(len(plan) == 20 and len(set(plan)) == 20, "schedule must have 20 distinct runs")
    expected = set()
    for name, v, m in plan:
        expected |= {p.name for p in run_files(folder, name, v, m)[1:]}
    present = {p.name for p in folder.iterdir()}
    hidden = sorted(n for n in present if n.startswith("."))
    present -= set(hidden)
    need(present == expected, f"outputs differ: missing {sorted(expected - present)}, "
                              f"unexpected {sorted(present - expected)}")
    floor = max((work / n).stat().st_mtime_ns for n in ("inputs.json", "environment.json"))
    runs = {}
    for i, (name, v, m) in enumerate(plan):
        key, tif, rec, wall = run_files(folder, name, v, m)
        w = json.loads(wall.read_text())
        need(set(w) == {"seconds", "input_sha256", "hashes"}, f"{wall.name} keys")
        s = w["seconds"]
        need(isinstance(s, (int, float)) and math.isfinite(s) and s > 0, f"{wall.name} seconds")
        need(w["input_sha256"] == inputs[f"{name}.{v}"]["sha256"], f"{wall.name} input hash")
        raw = rec.read_bytes()
        tif_sha = sha256_file(tif)
        need(w["hashes"] == {tif.name: tif_sha, rec.name: sha(raw)}, f"{wall.name}: file hashes differ")
        top = wall.stat().st_mtime_ns
        for p in (tif, rec):
            need(floor <= p.stat().st_mtime_ns <= top, f"{p.name} written out of schedule order")
        floor = top
        runs[key] = dict(order=i, surface=name, version=v, method=m, seconds=float(s), tif=tif,
                         tif_sha=tif_sha, tif_bytes=tif.stat().st_size, receipt=json.loads(raw),
                         receipt_sha=sha(raw), receipt_bytes=len(raw), wall_sha=sha256_file(wall))
    return plan, runs, hidden


def check_fresh(r, run, img, shape, ck, env):
    h, w = shape[1:]
    need(r["mode"] == "metal_stem" and r["checkpoint_sha256"] == ck, "fresh mode/checkpoint")
    need(r["dtype"] == "float32" and r["batch"] == 1 and r["device"] == "mps", "fresh dtype/batch/device")
    need(r["dimensions"] == dict(volume_zyx=shape, slab_z=[Z0, Z1], output_yx=[h, w], tile=TILE,
                                 stride=STRIDE), "fresh dimensions")
    need(r["tiff_sha256"] == run["tif_sha"] and r["tiff_file_bytes"] == run["tif_bytes"], "fresh TIFF")
    need(r["decoded_sha256"] == sha(img.tobytes()) and r["decoded_bytes"] == h * w, "fresh decoded")
    need(all(env["versions"].get(k) == x for k, x in r["versions"].items()), "fresh versions")


def check_sidecar(r, run, img, bind, man):
    need(r.get(refresh.SELF) == refresh.digest({k: x for k, x in r.items() if k != refresh.SELF}),
         "sidecar checksum")
    need(r["binding"] == bind, "sidecar binding (code, weights, shape, device or versions)")
    need(r["checkpoint_sha256"] == bind["checkpoint_sha256"], "sidecar checkpoint")
    need(r["tiff_sha256"] == run["tif_sha"] and r["decoded_sha256"] == sha(img.tobytes()), "sidecar TIFF")
    need(r["manifest"] == man, "sidecar manifest differs from the input on disk")


def refresh_counts(prior_man, man, h, w, box, nonempty):
    """Expected (invalidated, selected, computed, pixels) recomputed as rapido.refresh defines them."""
    mask, inval = refresh.invalidated(prior_man, man, h, w)
    if box and mask.any():
        r, c = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
        mask[r[0]:r[-1] + 1, c[0]:c[-1] + 1] = True
    sel = [t for t in refresh.tiles(h, w) if mask[t[0]:t[0] + TILE, t[1]:t[1] + TILE].any()]
    return inval, len(sel), sum(nonempty[t] for t in sel), int(mask.sum())


def check_cache_dir(path, final_bytes):
    names = sorted(p.name for p in path.iterdir())
    need(not any(n.endswith(".tmp") for n in names), f"{path.name}: leftover temporary files")
    entries = [n for n in names if n.endswith(".f32") and not n.startswith(".")]
    for n in entries:
        blob = (path / n).read_bytes()
        need(len(blob) == ENTRY and hashlib.sha256(n[:-4].encode() + blob[:_PAYLOAD]).digest()
             == blob[_PAYLOAD:], f"{path.name}/{n}: corrupt entry")
    total = len(entries) * ENTRY
    need(total == final_bytes, f"{path.name}: {total} bytes on disk, final receipt {final_bytes}")
    return dict(entries=len(entries), bytes_on_disk=total, final_receipt_cache_bytes=final_bytes,
                ignored_hidden=[n for n in names if n.startswith(".")])


# ---- scoring -----------------------------------------------------------------------------------

def score_surface(surf, data, work, runs, inputs, env, ck):
    name, shape = surf["name"], surf["shape"]
    h, w = shape[1:]
    zarrs = [data / (name + ".zarr"), work / f"{name}.1.zarr", work / f"{name}.2.zarr"]
    ntiles = len(refresh.tiles(h, w))
    bind = dict(format=refresh.FORMAT, code={n: env["code"][n] for n in refresh.SOURCES},
                checkpoint_sha256=ck, volume_zyx=shape, slab_z=[Z0, Z1], dtype="float32", batch=1,
                device="mps", tile=TILE, stride=STRIDE, versions=env["versions"])
    res = dict(name=name, shape=shape, cases=[])
    prev, prior_man, prior_cache_bytes, points = {}, None, 0, None
    for v in range(3):
        info = inspect_volume(zarrs[v], shape, v == 0)
        need(info["sha256"] == inputs[f"{name}.{v}"]["sha256"], f"{name}.{v}: input hash changed")
        nonempty = info.pop("nonempty")
        nfull = sum(nonempty.values())
        man = info.pop("manifest")
        if v == 0:
            inv = json.loads((Path("manifests") / (name + ".json")).read_text())["files"]
            need(filelist(zarrs[0]) == inv, f"{name}: public input differs from inventory")
            points = info["points"]
            res["edit_points_yxk"] = points
            changed_in = None
        else:
            new = points[:1] if v == 1 else points[1:3]
            changed_in, other = input_change(zarrs[v - 1], zarrs[v], h, w)
            need(other == 0, f"{name}.{v}: layers outside 6..22 changed")
            need(not (changed_in & ~edit_area(new, h, w)).any(), f"{name}.{v}: change outside edit cells")
        need(inputs[f"{name}.{v}"]["points"] == points[:(0, 1, 3)[v]], f"{name}.{v}: edit points")

        methods = ("update", "cache") if v == 0 else METHODS
        rk = {m: f"{name}.{v}.{m}" for m in methods}
        img = {m: load_map(runs[rk[m]]["tif"], h, w) for m in methods}
        for m in methods:
            run, r = runs[rk[m]], runs[rk[m]]["receipt"]
            run["nonempty_tiles"] = nfull
            if m == "fresh":
                check_fresh(r, run, img[m], shape, ck, env)
                need(r["tiles_total"] == ntiles and r["tiles_computed"] == nfull, "fresh tile counts")
            elif m == "cache":
                need(r["checkpoint_sha256"] == ck and r["tiff_sha256"] == run["tif_sha"], "cache receipt")
                need(r["tiles_total"] == ntiles and r["tiles_computed"] + r["tiles_hits"] == nfull,
                     "cache tile counts")
                need(r["cache_bytes"] == prior_cache_bytes + r["tiles_computed"] * ENTRY,
                     "cache bytes disagree with computed tiles")
            else:
                check_sidecar(r, run, img[m], bind, man)
                if v == 0:
                    need(r["mode"] == "full" and r["base_tiff_sha256"] is None
                         and r["base_sidecar_sha256"] is None, "initial refresh mode/base")
                    want = (ntiles, ntiles, nfull, h * w)
                else:
                    base = runs[f"{name}.{v - 1}.update"]
                    need(r["mode"] == m, f"{rk[m]}: mode")
                    need(r["base_tiff_sha256"] == base["tif_sha"]
                         and r["base_sidecar_sha256"] == base["receipt_sha"], f"{rk[m]}: base link")
                    want = refresh_counts(prior_man, man, h, w, m == "box", nonempty)
                got = (r["tiles_invalidated"], r["tiles_selected"], r["tiles_computed"], r["pixels_rewritten"])
                need(r["tiles_total"] == ntiles and got == want, f"{rk[m]}: tile counts {got} != {want}")

        if v == 0:
            a = agreement(img["update"], img["cache"])
            runs[rk["cache"]]["agreement_with_full"] = a
            res["initialization"] = dict(
                input_sha256=info["sha256"], nonempty_tiles=nfull, tiles_total=ntiles,
                refresh_full_seconds=runs[rk["update"]]["seconds"],
                tilecache_seconds=runs[rk["cache"]]["seconds"],
                tilecache_vs_refresh_full=a, gates=dict(identical_to_full=a["identical"]))
            prev = dict(fresh=img["update"], update=img["update"], cache=img["cache"])
        else:
            full = img["fresh"]
            agree = {m: agreement(full, img[m]) for m in ("update", "box", "cache")}
            for m, a in agree.items():
                runs[rk[m]]["agreement_with_full"] = a
            base_of = dict(fresh="fresh", update="update", box="update", cache="cache")
            ch = {m: changes(prev[base_of[m]], img[m], changed_in) for m in METHODS}
            sec = {m: runs[rk[m]]["seconds"] for m in METHODS}
            base = runs[f"{name}.{v - 1}.update"]
            retained = base["tif_bytes"] + base["receipt_bytes"]
            calls = {m: runs[rk[m]]["receipt"]["tiles_computed"] for m in METHODS}
            case = dict(
                surface=name, version=v, input_sha256=info["sha256"],
                changed_input_pixels_layers_6_22=int(changed_in.sum()),
                new_edit_points_yxk=points[:1] if v == 1 else points[1:3],
                wall_seconds=sec,
                full_over_method_wall_ratio={m: speed_ratio(sec["fresh"], sec[m]) for m in ("update", "box", "cache")},
                forward_calls=dict(calls, nonempty_tiles=nfull, tiles_total=ntiles),
                update_tiles_invalidated=runs[rk["update"]]["receipt"]["tiles_invalidated"],
                agreement_with_full=agree,
                output_changes=dict(ch, reference="fresh vs previous full map (v0: refresh full); update/box vs "
                                                  "previous refresh TIFF; cache vs previous cache map"),
                storage_before_update=dict(prior_refresh_tiff_file_bytes=base["tif_bytes"],
                                           prior_refresh_sidecar_bytes=base["receipt_bytes"],
                                           refresh_retained_bytes=retained,
                                           prior_tilecache_cache_bytes=prior_cache_bytes,
                                           refresh_over_cache=retained / prior_cache_bytes if prior_cache_bytes else None),
            )
            case["gates"] = case_gates(sec["fresh"], sec["update"], calls["fresh"], calls["update"], retained,
                                       prior_cache_bytes, all(a["identical"] for a in agree.values()),
                                       ch["fresh"]["changed_pixels"])
            res["cases"].append(case)
            prev = dict(fresh=img["fresh"], update=img["update"], cache=img["cache"])
        prior_man = man
        prior_cache_bytes = runs[rk["cache"]]["receipt"]["cache_bytes"]
        del img, changed_in
    res["cache_directory"] = check_cache_dir(work / (name + ".cache"), prior_cache_bytes)
    return res


def run_row(key, r):
    c = r["receipt"]
    return dict(key=key, order=r["order"], surface=r["surface"], version=r["version"], method=r["method"],
                wall_seconds=r["seconds"], seconds_zarr_to_tiff=c.get("seconds_zarr_to_tiff"),
                mode=c.get("mode"), tiles_total=c.get("tiles_total"), nonempty_tiles=r.get("nonempty_tiles"),
                tiles_computed=c.get("tiles_computed"), tiles_hits=c.get("tiles_hits"),
                tiles_invalidated=c.get("tiles_invalidated"), tiles_selected=c.get("tiles_selected"),
                pixels_rewritten=c.get("pixels_rewritten"), tiff_file_bytes=r["tif_bytes"],
                receipt_file_bytes=r["receipt_bytes"], cache_bytes=c.get("cache_bytes"),
                peak_rss_bytes=c.get("peak_rss_bytes"), agreement_with_full=r.get("agreement_with_full"),
                tiff_sha256=r["tif_sha"], receipt_sha256=r["receipt_sha"], wall_sha256=r["wall_sha"])


def summarize(surfaces, verdict_):
    yes = lambda b: "yes" if b else "NO"
    lines = [f"VERDICT {verdict_} (protocol-refresh.json; single observations, no ink-accuracy claim)"]
    for s in surfaces:
        i = s["initialization"]
        lines.append(f"{s['name']} v0: refresh full {i['refresh_full_seconds']:.1f} s, tile cache "
                     f"{i['tilecache_seconds']:.1f} s, identical {yes(i['gates']['identical_to_full'])}")
        for c in s["cases"]:
            sec, rat, f, st, g = (c["wall_seconds"], c["full_over_method_wall_ratio"], c["forward_calls"],
                                  c["storage_before_update"], c["gates"])
            o = c["output_changes"]["fresh"]
            lines.append(
                f"{s['name']} v{c['version']}: full {sec['fresh']:.1f} s | update {sec['update']:.1f} s "
                f"({rat['update']:.2f}x) | box {sec['box']:.1f} s ({rat['box']:.2f}x) | cache {sec['cache']:.1f} s "
                f"({rat['cache']:.2f}x); calls update {f['update']}/{f['fresh']}; refresh bytes "
                f"{st['refresh_retained_bytes'] / 1e6:.1f} MB vs cache {st['prior_tilecache_cache_bytes'] / 1e6:.1f} MB; "
                f"identical {'/'.join(yes(c['agreement_with_full'][m]['identical']) for m in ('update', 'box', 'cache'))}"
                f" (update/box/cache); changed px {o['changed_pixels']}, flips@128 {o['flips_at_128']}, "
                f"outside input edit {o['changed_outside_input_edit']}; gates "
                + ", ".join(f"{k} {yes(x)}" for k, x in g.items()))
    return lines


def score(data, work):
    data, work = Path(data), Path(work)
    spec = json.loads(PROTOCOL.read_text())
    need(sha256_file("protocol-rapido.json") == spec["parent"], "parent protocol hash")
    ck = spec["sha256"]
    env = check_environment(work)
    inputs = json.loads((work / "inputs.json").read_text())
    need(set(inputs) == {f"{s['name']}.{v}" for s in spec["surfaces"] for v in range(3)}, "inputs.json keys")
    plan, runs, hidden = check_runs(work, spec, inputs)
    surfaces = [score_surface(s, data, work, runs, inputs, env, ck) for s in spec["surfaces"]]
    gates = [s["initialization"]["gates"] for s in surfaces] + [c["gates"] for s in surfaces for c in s["cases"]]
    v = verdict(gates)
    from .refresh import versions
    return dict(
        format=FORMAT, verdict=v, summary=summarize(surfaces, v),
        protocol=dict(sha256=sha256_file(PROTOCOL), parent=spec["parent"], checkpoint_sha256=ck),
        rule="All gates mandatory; otherwise STOP for this extension. Gates apply only to the nonrectangular "
             "refresh update; box and cache comparisons are descriptive. No averaging over unequal changes.",
        surfaces=surfaces,
        runs=[run_row(f"{n}.{ver}.{m}", runs[f"{n}.{ver}.{m}"]) for n, ver, m in plan],
        verification=dict(runs=len(plan), schedule_order_checked=True, inputs_rehashed=len(inputs),
                          ignored_hidden_output_files=hidden, code=env["code"]),
        environment=dict(benchmark=env["versions"], scoring=versions(),
                         scoring_same_as_benchmark=versions() == env["versions"]),
    )


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rapido.refresh_score", description=__doc__.split("\n")[0])
    ap.add_argument("data", type=Path)
    ap.add_argument("work", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args(argv)
    if a.out.exists():
        ap.error(f"refusing to overwrite {a.out}")
    report = score(a.data, a.work)
    with open(a.out, "x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print("\n".join(report["summary"]))
    return report


if __name__ == "__main__":
    main()

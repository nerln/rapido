"""One-shot audit and score of the Rapido Focus trial (PLAN.md).

    PYTHONPATH=REPO:REPO/mesh python audit.py REPO DATA CHECKPOINT

Run once from WORK by run.zsh after focus_trial.py has exited. Without trusting the trial's verdict it
re-verifies the freeze (WORK files, REPO code, DATA fixtures, checkpoint, versions, MPS flags, processor),
then reads only completed output: WORK/trial.exit, results/verdict.json and the records and PNGs whose
SHA-256 that verdict lists. It recomputes every PLAN.md gate from the records, frozen.json, the decoded
reference TIFFs and the decoded PNGs and writes WORK/audit.json exclusively. Fail closed: any error,
missing or inconsistent item gives STOP. Exit 0 PASS, 1 STOP, 2 refused (usage or audit.json exists).
verify_freeze() is also called by run.zsh before the trial. No CT block is read, no model is loaded.
"""
import hashlib
import json
import os
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image

import lock

WORK = Path(__file__).resolve().parent
KEYS = ("343", "306")
T, VIEW, LRU, CHUNK = lock.TILE, lock.SIDE, lock.LRU, lock.CHUNK
MPS_FLAGS = ("PYTORCH_MPS_FAST_MATH", "PYTORCH_MPS_PREFER_METAL")
TRIAL_CODE = {"focus", "focus_trial", "mesh_render.dylib"}      # must be among the trial's hashed modules


class Fail(Exception):
    """An audit check failed (fixed messages only, never paths)."""


def need(ok, what):
    if not ok:
        raise Fail(what)


def guarded(fn, *a):
    try:  # lock.py refuses with SystemExit
        return fn(*a)
    except SystemExit as e:
        raise Fail(str(e)) from None


def regular(path):
    need(path.is_file() and not path.is_symlink(), f"missing or irregular file {path.name}")
    return path


def loads(raw):
    def pairs(items):
        need(len({k for k, _ in items}) == len(items), "duplicate JSON key")
        return dict(items)

    def constant(_):
        raise Fail("non-finite JSON number")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def load(path):
    return loads(regular(path).read_bytes())


def image(path, fmt, sha=None):
    if sha is not None:
        need(lock.sha(regular(path)) == sha, f"{fmt} SHA-256")
    with Image.open(regular(path)) as im:
        need(im.format == fmt and im.mode == "L" and getattr(im, "n_frames", 1) == 1, f"{fmt} format")
        return np.array(im)


def inventory(path, key):
    prefix = f"ct/{key}/"
    return {r["path"][len(prefix):] for r in load(path) if str(r.get("path", "")).startswith(prefix)}


def code_name(module):
    """Trial module name -> frozen logical path."""
    if module.endswith(".dylib"):
        return f"REPO/mesh/{module}"
    if module.startswith("rapido."):
        return f"REPO/rapido/{module[7:]}.py"
    return f"REPO/mesh/{module}.py"


# ------------------------------------------------------------------ freeze

def verify_freeze(repo, data, checkpoint):
    """Every pin of WORK/frozen.json still holds. Returns (frozen, its SHA-256)."""
    repo, data, ckpt = (Path(p).resolve() for p in (repo, data, checkpoint))
    need(Path.cwd().resolve() == WORK, "not run from WORK")
    need(repo != WORK and repo not in WORK.parents and WORK not in repo.parents, "WORK must be outside REPO")
    need(data != repo and repo not in data.parents, "DATA must be outside REPO")
    raw = regular(WORK / "frozen.json").read_bytes()
    fz = loads(raw)
    need(fz.get("protocol") == "PLAN.md" and set(fz.get("subjects", {})) == set(KEYS), "frozen.json layout")
    need(fz["work"] == {n: lock.sha(regular(WORK / n)) for n in lock.WORK_FILES}, "WORK files differ from freeze")
    code = guarded(lock.pin_code, repo)
    need(code == fz["code"] and "REPO/mesh/focus_trial.py" in code, "REPO code differs from freeze")
    need(lock.sha(regular(ckpt)) == fz["checkpoint"]["sha256"] == lock.CHECKPOINT, "checkpoint differs from freeze")
    fx = fz["fixtures"]
    need(fx and all(n.startswith("DATA/") and ".." not in n.split("/") for n in fx), "fixture names")
    need(all(lock.sha(regular(data / n[5:])) == h for n, h in fx.items()), "DATA fixtures differ from freeze")
    need(guarded(lock.environment) == fz["versions"], "versions differ from freeze")
    need(all(os.environ.get(k, "") == "" for k in MPS_FLAGS), "MPS fast_math/prefer_metal set")
    cpu = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                         text=True, check=True).stdout.strip()
    for key in KEYS:
        v = load(data / "run" / f"{key}.json")["versions"]           # pinned by the fixtures above
        need(cpu and v.get("processor") == cpu and v.get("fast_math") == "" and v.get("prefer_metal") == "",
             "processor or MPS flags differ from the reference run")
    return fz, hashlib.sha256(raw).hexdigest()


# ------------------------------------------------------------------ score

def subject(key, fs, fz, rec, s, data, results):
    """Independent per-read and total checks for one subject -> (report, gates)."""
    H, W = fs["pixel_hw"]
    after = image(data / "run" / f"{key}.after.tif", "TIFF")
    ct1 = image(data / "run" / f"{key}.ct1.tif", "TIFF")
    need(after.shape == ct1.shape == (H, W) and lock.digest(after) == fs["after_decoded_sha256"]
         and lock.digest(ct1) == fs["ct1_decoded_sha256"], "reference arrays differ from freeze")
    reads, rows = fs["reads"], rec["rows"]
    need(rec["key"] == key and rec["view"] == VIEW and rec["cache_tiles"] == LRU and rec["pixel_hw"] == [H, W]
         and len(rows) == len(reads) and [r["i"] for r in rows] == list(range(len(rows))), "record layout")
    inv = inventory(data / f"{key}-ct.json", key)
    revised = rec["revised_keys"]
    need(len(revised) == rec["revised_blocks"] == fs["revised_keys"] and lock.list_sha(revised) == fs["revised_sha256"]
         and set(revised) <= inv, "revised baseline differs from freeze")
    revised = set(revised)
    full_calls, full_blocks = fs["forecast"]["full_calls"], fs["revised_keys"]

    lru, nonzero, agree = OrderedDict(), 0, 0
    ok = dict.fromkeys(("window", "tiles", "hits", "fresh_empty", "calls", "keys", "digests"), True)
    mismatch = dict(map=0, center=0)
    for r, fr in zip(rows, reads):
        f, x, y = r["focus"], r["x"], r["y"]
        tiles = [tuple(t) for t in fr["tiles"]]
        missing = [t for t in tiles if t not in lru]
        for t in tiles:
            lru[t] = True
            lru.move_to_end(t)
        while len(lru) > LRU:
            lru.popitem(last=False)
        fe = [tuple(o) for o in f["fresh_empty_origins"]]
        fetched, planned = r["fetched"], r["plan_keys"]
        c = dict(
            window=[x, y] == [fr["x"], fr["y"]] and r["w"] == r["h"] == VIEW
            and r["role"] == ("return" if fr["ret"] else "request") and 0 <= x <= W - VIEW and 0 <= y <= H - VIEW,
            tiles=[tuple(t) for t in r["tiles"]] == tiles and f["tiles"] == len(tiles),
            hits=f["hits"] == fr["hits"] == len(tiles) - len(missing),
            fresh_empty=fe == [t for t in missing if t in fe] and f["tiles"] == f["calls"] + len(fe) + f["hits"]
            and len(fe) <= f["empty"] and all(not ct1[a:a + T, b:b + T].any() for a, b in fe),
            calls=f["calls"] == f["counted_calls"],
            keys=fetched == sorted(set(fetched)) and len(fetched) == f["keys"] == f["key_reads"]
            and lock.list_sha(fetched) == f["keys_sha256"] and set(fetched) <= set(planned) <= revised)
        for k, v in c.items():
            ok[k] = ok[k] and bool(v)
        agree += lock.list_sha(fetched) == fr["needed_sha256"]
        png = {k: image(results / "png" / f"{key}_{r['i']:02d}_{k}.png", "PNG", r["png"][k]) for k in ("focus", "ct")}
        for k, ref, tag, rk in (("focus", after, "map", "reference"), ("ct", ct1, "center", "reference_ct")):
            want = ref[y:y + VIEW, x:x + VIEW]
            shaped = png[k].shape == want.shape == (VIEW, VIEW)
            n = int(np.count_nonzero(png[k] != want)) if shaped else VIEW * VIEW
            mismatch[tag] += n
            ok["digests"] = ok["digests"] and shaped and r["diff"][tag]["pixels"] == n \
                and r["sha"][k] == lock.digest(png[k]) and r["sha"][rk] == lock.digest(want)
        if r["role"] == "request":
            nonzero += int(np.count_nonzero(png["focus"]))

    req, ret = rows[:-1], rows[-1]
    blocks = set().union(*(r["fetched"] for r in req))
    every = blocks | set(ret["fetched"])
    rc = rec["receipts"]
    meta = fz["fixtures"][f"DATA/ct/{key}/.zarray"]
    fo = rc["focus"]
    receipts = (set(rc) == {"focus", "audit", "ablation"}
                and all(x["ok"] is True and x["network_bytes"] == 0 and x["metadata_sha256"] == meta
                        and set(x["keys"]) <= inv and x["chunks"] == len(x["keys"]) for x in rc.values())
                and fo["keys"] == sorted(every) and fo["raw_bytes"] == len(every) * CHUNK ** 3
                and fo["key_reads"] == sum(r["focus"]["key_reads"] for r in rows)
                and fo["invocations"] == sum(r["focus"]["fetches"] for r in rows))
    ok["baseline"] = s["full"]["calls"] == full_calls and s["full"]["blocks"] == full_blocks
    first, rf = req[0]["focus"], ret["focus"]
    calls = sum(r["focus"]["calls"] for r in req)
    cover = np.zeros((H, W), bool)
    for r in req:
        cover[r["y"]:r["y"] + VIEW, r["x"]:r["x"] + VIEW] = True
    gates = dict(
        maps_exact=mismatch["map"] == 0, centers_exact=mismatch["center"] == 0,
        count_checks=all(ok.values()), ct_receipts=receipts,
        first_view_below_quarter=4 * first["calls"] < full_calls and 4 * len(req[0]["fetched"]) < full_blocks,
        fewer_after_requests=calls < full_calls and len(blocks) < full_blocks,
        nonempty_prediction=nonzero > 0,
        return_free=rf["calls"] == rf["counted_calls"] == 0 and ret["fetched"] == [] and rf["key_reads"] == 0,
        ablation_centers_exact=all(r["ablation"]["center"]["pixels"] == 0 for r in req))
    report = dict(
        requests=len(req), full=dict(calls=full_calls, blocks=full_blocks), mismatch=mismatch, checks=ok,
        first=dict(site=req[0]["site"], calls=first["calls"], blocks=len(req[0]["fetched"]), tiles=first["tiles"]),
        totals=dict(tiles=sum(r["focus"]["tiles"] for r in req), calls=calls, hits=sum(r["focus"]["hits"] for r in req),
                    fresh_empty=sum(len(r["focus"]["fresh_empty_origins"]) for r in req),
                    key_reads=sum(r["focus"]["key_reads"] for r in req), unique_blocks=len(blocks),
                    raw_bytes=len(blocks) * CHUNK ** 3, nonzero=nonzero, coverage_pixels=int(cover.sum())),
        returned=dict(tiles=rf["tiles"], hits=rf["hits"], calls=rf["calls"], keys=len(ret["fetched"])),
        forecast=dict(fs["forecast"], reads_agreeing=agree, reads=len(rows),
                      note="call gates hold by construction; CT-block gates are the lock.py geometric forecast"),
        reported=dict(centres_on_valid_cells=fs.get("centres_on_valid_cells"), unique_pixels=fs.get("unique_pixels"),
                      changed_box_pixels=fs.get("changed_box_pixels"), changed_box_covered=fs.get("changed_box_covered")),
        ablation=s.get("ablation"))
    return report, gates


def score(fz, data, results, exit_code):
    """Gates from completed trial output; reads no record the verdict does not hash."""
    need(exit_code in ("0", "1"), "trial did not complete")
    v = load(results / "verdict.json")
    need(v.get("verdict") in ("PASS", "STOP") and (v["verdict"] == "PASS") == (exit_code == "0"),
         "trial exit code vs verdict")
    names = {"letters": "WORK/letters343.json", "checkpoint": "CHECKPOINT"}
    pins = dict(fz["fixtures"], **{"WORK/letters343.json": fz["work"]["letters343.json"],
                                   "CHECKPOINT": fz["checkpoint"]["sha256"]})
    need({names.get(n, f"DATA/{n}"): h for n, h in v["inputs"].items()} == pins, "trial inputs differ from freeze")
    need(TRIAL_CODE <= set(v["code"]) and all(fz["code"].get(code_name(n)) == h for n, h in v["code"].items()),
         "trial code differs from freeze")
    need(set(v["versions"]) == {"python", "numpy", "torch", "pillow"}
         and all(fz["versions"].get(k) == x for k, x in v["versions"].items()), "trial versions differ from freeze")
    p = v["plan"]
    need(p["view"] == VIEW and p["cache_tiles"] == LRU and p["device"] == "mps", "trial plan constants")
    subjects, gates = {}, {}
    for key in KEYS:
        s = v.get("subjects", {}).get(key)
        if not isinstance(s, dict) or "records_sha256" not in s:
            gates[key] = dict(recorded=False)                 # incomplete: not read
            continue
        path = results / f"records_{key}.json"
        need(lock.sha(regular(path)) == s["records_sha256"], "records SHA-256 vs verdict")
        subjects[key], gates[key] = subject(key, fz["subjects"][key], fz, load(path), s, data, results)
    passed = v["verdict"] == "PASS" and all(all(g.values()) for g in gates.values())
    return dict(verdict="PASS" if passed else "STOP", gates=gates, subjects=subjects,
                trial=dict(verdict=v["verdict"], exit_code=int(exit_code), error=v.get("error"),
                           checks=v.get("checks"), records={k: v["subjects"][k]["records_sha256"] for k in subjects}))


def main(argv):
    if len(argv) != 3:
        print("usage: python audit.py REPO DATA CHECKPOINT", file=sys.stderr)
        return 2
    out = WORK / "audit.json"
    if os.path.lexists(out):
        print("REFUSE: audit.json exists (one shot)", file=sys.stderr)
        return 2
    result = dict(protocol="PLAN.md", verdict="STOP")
    try:
        fz, result["frozen_sha256"] = verify_freeze(*argv)
        exit_code = regular(WORK / "trial.exit").read_text().strip()
        result.update(score(fz, Path(argv[1]).resolve(), WORK / "results", exit_code))
    except Exception as e:  # fail closed
        result.update(verdict="STOP", error=dict(type=type(e).__name__, check=str(e) if isinstance(e, Fail) else None))
    verdict = result["verdict"]
    try:
        text = json.dumps(result, indent=1, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        verdict, text = "STOP", json.dumps(dict(protocol="PLAN.md", verdict="STOP", error=dict(type="serialization")))
    with open(out, "x") as f:
        f.write(text + "\n")
    print(verdict, hashlib.sha256((text + "\n").encode()).hexdigest())
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

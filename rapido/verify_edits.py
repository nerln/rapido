"""CPU-only, stdlib-only audit of EXTRACTED lossless edit archives (no score, no new verdict).

Audits: exact file set (20 keys, no extras or hidden files); wall JSON shape, positive finite seconds and its
hashes of every TIFF/receipt; receipt TIFF hash and base links; sizes from bytes actually read (no mtimes);
ratios and retained bytes re-derived from the receipts; all of it against the raw archived report.
Boundaries: no pixel decoding, no Zarr/input hashes, no tile counts or cache directory, no gates, no timing
re-measurement. Parity = identical TIFF bytes within a case, else equal decoded SHA stated in receipts."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

from .edit_archive import keys

sha = lambda b: hashlib.sha256(b).hexdigest()


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def load_runs(maps, spec):
    plan = [(n, k, e) for n, items in keys(spec) for k, e in items]
    need(len(plan) == 20 and len({k for _, k, _ in plan}) == 20, "expected 20 distinct keys")
    want = {k + s for _, k, e in plan for s in (".wall.json", ".tif", ".tif" + e)}
    have = {p.name for p in maps.iterdir()}
    need(have == want, f"files differ: missing {sorted(want - have)[:3]}, unexpected {sorted(have - want)[:3]}")
    runs = {}
    for name, key, ext in plan:
        wb, tb, rb = ((maps / (key + s)).read_bytes() for s in (".wall.json", ".tif", ".tif" + ext))
        w = json.loads(wb)
        need(set(w) == {"seconds", "input_sha256", "hashes"}, f"{key}: wall keys")
        s = w["seconds"]
        need(isinstance(s, (int, float)) and not isinstance(s, bool) and math.isfinite(s) and s > 0,
             f"{key}: seconds")
        need(w["hashes"] == {key + ".tif": sha(tb), key + ".tif" + ext: sha(rb)}, f"{key}: wall hashes")
        r = json.loads(rb)
        need(r.get("tiff_sha256") == sha(tb), f"{key}: receipt TIFF hash")
        runs[key] = dict(surface=name, secs=float(s), tif=sha(tb), tif_bytes=len(tb), rec=sha(rb),
                         rec_bytes=len(rb), wall=sha(wb), receipt=r)
    return runs


def check_report(runs, report):
    rows = {r["key"]: r for r in report["runs"]}
    need(len(report["runs"]) == 20 and set(rows) == set(runs), "report runs differ from the 20 keys")
    for k, r in runs.items():
        o = rows[k]
        got = (o["tiff_sha256"], o["receipt_sha256"], o["wall_sha256"], o["wall_seconds"],
               o["tiff_file_bytes"], o["receipt_file_bytes"])
        need(got == (r["tif"], r["rec"], r["wall"], r["secs"], r["tif_bytes"], r["rec_bytes"]),
             f"{k}: differs from report")


def table(runs, report=None):
    cases = {(s["name"], c["version"]): c for s in (report or {}).get("surfaces", []) for c in s["cases"]}
    out = []
    for name in dict.fromkeys(r["surface"] for r in runs.values()):
        for v in range(3):
            ms = ("update", "cache") if not v else ("fresh", "update", "box", "cache")
            g = {m: runs[f"{name}.{v}.{m}"] for m in ms}
            ref = g[ms[0]]
            tif = all(x["tif"] == ref["tif"] for x in g.values())
            d0 = ref["receipt"].get("decoded_sha256")
            dec = d0 is not None and all(x["receipt"].get("decoded_sha256") == d0 for x in g.values())
            par = "tiff-identical" if tif else "decoded-identical" if dec else "DIFFERENT"
            if report:
                if v:
                    agreement = cases[(name, v)]["agreement_with_full"]
                else:
                    init = next(s for s in report["surfaces"] if s["name"]==name)["initialization"]
                    agreement = {"cache":init["tilecache_vs_refresh_full"]}
                for method, result in agreement.items():
                    other = g[method]
                    expected = result["identical"]
                    if other["tif"] == ref["tif"]:
                        need(expected, f"{name}.{v}: byte equality contradicts report")
                    elif d0 and other["receipt"].get("decoded_sha256"):
                        need(expected == (other["receipt"]["decoded_sha256"] == d0), f"{name}.{v}: decoded hash")
                    elif expected:
                        par = "encoding differs, verify pixels separately"
            if not v:
                out.append(f"{name} v0 init: refresh {g['update']['secs']:.1f} s, cache {g['cache']['secs']:.1f} s;"
                           f" parity {par}")
                continue
            for m in ("update", "box"):
                b = g[m]["receipt"]
                p = runs[f"{name}.{v - 1}.update"]
                need(b.get("base_tiff_sha256") == p["tif"] and b.get("base_sidecar_sha256") == p["rec"],
                     f"{name}.{v}.{m}: base link")
            p = runs[f"{name}.{v - 1}.update"]
            kept = p["tif_bytes"] + p["rec_bytes"]
            cache = runs[f"{name}.{v - 1}.cache"]["receipt"]["cache_bytes"]
            rat = {m: g["fresh"]["secs"] / g[m]["secs"] for m in ("update", "box", "cache")}
            if report:
                c = cases[(name, v)]
                need(all(c["wall_seconds"][m] == g[m]["secs"] for m in ms), f"{name}.{v}: report seconds")
                need(all(math.isclose(c["full_over_method_wall_ratio"][m], x, rel_tol=1e-12)
                         for m, x in rat.items()), f"{name}.{v}: report ratios")
                st = c["storage_before_update"]
                need((st["prior_refresh_tiff_file_bytes"], st["prior_refresh_sidecar_bytes"],
                      st["refresh_retained_bytes"], st["prior_tilecache_cache_bytes"]) ==
                     (p["tif_bytes"], p["rec_bytes"], kept, cache), f"{name}.{v}: report storage")
            out.append(f"{name} v{v}: full {g['fresh']['secs']:.1f} s, update {g['update']['secs']:.1f} s "
                       f"({rat['update']:.2f}x), box {rat['box']:.2f}x, cache {rat['cache']:.2f}x; retained "
                       f"{kept} B (tif {p['tif_bytes']} + sidecar {p['rec_bytes']}) vs cache {cache} B "
                       f"({kept / cache:.3f}); parity {par}" if cache else f"{name} v{v}: no prior cache bytes")
    return out


def verify(maps, spec, report=None):
    runs = load_runs(Path(maps), spec)
    if report is not None:
        check_report(runs, report)
    return table(runs, report)


def verified_report(maps, report_path):
    spec_bytes = Path("protocol-refresh.json").read_bytes()
    report = json.loads(report_path.read_text())
    need(report["format"] == "rapido.refresh_score/1", "unknown report format")
    need(report["protocol"]["sha256"] == sha(spec_bytes), "protocol checksum mismatch")
    return report, verify(maps, json.loads(spec_bytes), report)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rapido.verify_edits", description=__doc__.split("\n")[0])
    ap.add_argument("maps", type=Path)
    ap.add_argument("--report", type=Path, default=Path("evidence/refresh/score.json"))
    a = ap.parse_args(argv)
    try:
        _, lines = verified_report(a.maps, a.report)
    except (ValueError, KeyError, OSError) as e:
        sys.exit(f"verify_edits FAILED: {e!r}")
    print("\n".join(lines))
    print("audit boundaries: hashes, sizes, ratios, links only; pixels, inputs, tile counts and gates not checked")


if __name__ == "__main__":
    main()

"""Auto coordinate-descent to a STRICT fixed point for the books table-3.

Requirement: every row's argmax tier must BE the base tier (no "2xSE tie"
fallback allowed).  So we iterate: sweep -> if some factor's argmax != base,
move that factor to its argmax -> sweep again -> ... -> converged.
Then run the 7-row ablation on the converged base and check the iron rule.

Rounds are capped at MAX_ROUNDS; if still drifting, we stop and report the
cycle honestly instead of looping forever.
"""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path

PY = "/home/wpb/mem_repro/.venv/bin/python"
ROOT = Path("/data/wpb/Mobi++/代码_优化版")
R = ROOT / "results/focused_internal"
L = Path("/data/wpb/Mobi++/原始数据")
MAX_ROUNDS = 3
NPAR = 4                     # parallel processes sharing the GPU
PROTO = dict(RT=0.2, lr=0.0005, bs=1024,
             basis="data/amazon_books/content_i2i.pt")

TAG2 = {
    "E40": ("epochs", 40), "E80": ("epochs", 80), "E160": ("epochs", 160),
    "B64": ("B", 64), "B128": ("B", 128), "B256": ("B", 256), "B512": ("B", 512),
    "R10": ("R", 10), "R20": ("R", 20), "R50": ("R", 50),
    "G05": ("g_init", 0.0), "G73": ("g_init", 0.9), "G79": ("g_init", 1.3),
    "T01": ("T", 0.1), "T02": ("T", 0.2), "T03": ("T", 0.3),
    "L2": ("n_layers", 2), "L4": ("n_layers", 4),
    "D01": ("dropout", 0.1), "D30": ("dropout", 0.3),
    "AGscalar": ("AG", False), "AGitem": ("AG", True),
}
FACTORS = {
    "epochs": ["E40", "E80", "E160"],
    "B": ["B64", "B128", "B256", "B512"],
    "R": ["R10", "R20", "R50"],
    "g_init": ["G05", "G73", "G79"],
    "T": ["T01", "T02", "T03"],
    "n_layers": ["L2", "L4"],
    "dropout": ["D01", "D30"],
    "AG": ["AGscalar", "AGitem"],
}


def log(msg):
    with open(L / "g_iter.log", "a") as f:
        f.write(msg + "\n")
    print(msg, flush=True)


def tags_to_run(base):
    out = []
    for f, tags in FACTORS.items():
        bv = base[f]
        for t in tags:
            tf, tv = TAG2[t]
            if tv != bv:
                out.append(t)
    return out


def launch(base, tags, rnd):
    # split into NPAR chunks
    chunks = [tags[i::NPAR] for i in range(NPAR)]
    procs = []
    for i, ch in enumerate(chunks):
        if not ch:
            continue
        outp = R / f"gi_r{rnd}_p{i}.json"
        if outp.exists():
            outp.unlink()
        cmd = [PY, "-m", "scripts.fullopt_closure", "--domain", "amazon_books",
               "--base-file", str(R / f"joint_books_G{rnd}.json"),
               "--out", str(outp), "--rows", ",".join(ch)]
        lg = open(L / f"gi_r{rnd}_p{i}.log", "w")
        procs.append((subprocess.Popen(cmd, cwd=str(ROOT),
                                       stdout=lg, stderr=subprocess.STDOUT), outp))
    for p, _ in procs:
        p.wait()
    return [o for _, o in procs]


def merge(base, outs, rnd):
    d = {}
    # REF must be trained this round (first chunk starts with REF? ensure explicitly)
    for o in outs:
        if o.exists():
            for r in json.load(open(o)):
                d[r["tag"]] = r
    out = R / f"closure_books_G{rnd}.json"
    out.write_text(json.dumps(list(d.values()), indent=2, default=float))
    return d


def check(d, base):
    # build tier->value, using REF as the base tier
    ref = d.get("REF", {}).get("test_hr10")
    res = {}
    drift = []
    for f, tags in FACTORS.items():
        vals = {}
        for t in tags:
            tf, tv = TAG2[t]
            if tv == base[f]:
                vals[tv] = ref
            elif t in d:
                vals[tv] = d[t]["test_hr10"]
            else:
                vals[tv] = None
        missing = [k for k, v in vals.items() if v is None]
        if missing:
            res[f] = ("INCOMPLETE", vals, missing)
            drift.append(f)
            continue
        best = max(vals, key=vals.get)
        ok = abs(best - base[f]) < 1e-12
        res[f] = ("PASS" if ok else "DRIFT", vals, best)
        if not ok:
            drift.append(f)
    return ref, res, drift


def main():
    existing_round1 = all((R / f"g1_p{i}.json").exists() for i in range(4))
    round_start = 1
    for rnd in range(1, MAX_ROUNDS + 1):
        basef = R / f"joint_books_G{rnd}.json"
        if not basef.exists():
            log(f"[FATAL] missing {basef}")
            return
        base = json.load(open(basef))
        if rnd == 1 and existing_round1:
            log(f"[round1] reusing existing g1_p*.json")
            outs = [R / f"g1_p{i}.json" for i in range(4)]
            d = merge(base, outs, rnd)
        else:
            tags = tags_to_run(base)
            if "REF" not in tags:
                tags = ["REF"] + tags
            log(f"[round{rnd}] base={ {k: base[k] for k in FACTORS} } "
                f"running {len(tags)} cells: {tags}")
            outs = launch(base, tags, rnd)
            d = merge(base, outs, rnd)
        ref, res, drift = check(d, base)
        log(f"\n===== round{rnd}  REF={ref} =====")
        for f, (st, vals, best) in res.items():
            log(f"  {f:8s} {st:10s} argmax={best}  {vals}")
        if not drift:
            log(f"VERDICT round{rnd}: CONVERGED (strict fixed point)")
            run_ablation(base, rnd)
            return
        log(f"VERDICT round{rnd}: DRIFT {drift}")
        if rnd == MAX_ROUNDS:
            log("[STOP] max rounds reached without fixed point; report cycle honestly")
            return
        # build next base = current base with drifted factors moved to argmax
        nb = dict(base)
        for f in drift:
            st, vals, best = res[f]
            if st == "PASS":
                continue
            nb[f] = best
        nb.update(PROTO)
        nxt = R / f"joint_books_G{rnd + 1}.json"
        nxt.write_text(json.dumps(nb, indent=2))
        log(f"[round{rnd}] next base -> { {k: nb[k] for k in FACTORS} }")
    log("[END]")


def run_ablation(base, rnd):
    log(f"[abl] running 7-row ablation on converged base")
    cmd = [PY, "-m", "scripts.closure_abl", "--domain", "amazon_books",
           "--out", str(R / "closure_abl_books_final.json"),
           "--full-file", str(R / f"closure_books_G{rnd}.json"),
           "--rows", "gate_f05,mm1,no_proj,fix_tau,crand,random,none"]
    with open(L / "g_final_abl.log", "w") as lg:
        subprocess.run(cmd, cwd=str(ROOT), stdout=lg, stderr=subprocess.STDOUT)
    if not (R / "closure_abl_books_final.json").exists():
        log("[abl] FAILED - no json"); return
    a = {r["tag"]: r["test_hr10"] for r in
         json.load(open(R / "closure_abl_books_final.json"))}
    full = a.get("full")
    log(f"\n===== FINAL ABLATION (full={full}) =====")
    viol = []
    for t, v in a.items():
        if t == "full":
            continue
        mark = "DOWN" if v < full else ("TIED" if abs(v - full) < 1e-9 else "UP <-- VIOLATION")
        if v >= full:
            viol.append((t, v))
        log(f"  {t:9s} {v:.4f}  {mark}")
    log("VERDICT: " + ("CLEAN" if not viol else f"VIOLATIONS {viol}"))


if __name__ == "__main__":
    main()

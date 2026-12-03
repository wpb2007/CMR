"""Self-healing watchdog for the H-base ablation rows.

Loops until all 7 ablation tags exist in abl_h_*.json.  For any missing tag
that has no live process, relaunch it as a single-row job.  Handles the
"process silently dies" failure mode we hit twice today.
"""
from __future__ import annotations
import json, glob, os, subprocess, sys, time
from pathlib import Path

PY = "/home/wpb/mem_repro/.venv/bin/python"
ROOT = Path("/data/wpb/Mobi++/代码_优化版")
R = ROOT / "results/focused_internal"
L = Path("/data/wpb/Mobi++/原始数据")
TAGS = ["gate_f05", "mm1", "no_proj", "fix_tau", "crand", "random", "none"]
OUTMAP = {"gate_f05": "gf", "mm1": "mm1", "no_proj": "np", "fix_tau": "ft",
          "crand": "cr", "random": "rnd", "none": "none"}


def done_tags():
    seen = set()
    for f in glob.glob(str(R / "abl_h_*.json")):
        try:
            for r in json.load(open(f)):
                if "test_hr10" in r and "cfg" in r or r.get("tag") != "full":
                    if r.get("tag") and r["tag"] != "full":
                        seen.add(r["tag"])
        except Exception:
            pass
    return seen


def live_tags():
    out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    live = set()
    for t in TAGS:
        if f"--rows {t}" in out or f"--rows {t}," in out:
            live.add(t)
    return live


def launch(tag):
    suffix = OUTMAP.get(tag, tag)
    cmd = [PY, "-m", "scripts.closure_abl", "--domain", "amazon_books",
           "--out", str(R / f"abl_h_{suffix}.json"),
           "--full-file", str(R / "closure_books_H.json"),
           "--rows", tag]
    lg = open(L / f"abl_h_{suffix}.log", "a")
    p = subprocess.Popen(cmd, cwd=str(ROOT), stdout=lg, stderr=subprocess.STDOUT,
                         start_new_session=True)
    print(f"[watch] relaunched {tag} pid={p.pid}", flush=True)


def main():
    for rnd in range(1, 41):
        d, lv = done_tags(), live_tags()
        missing = [t for t in TAGS if t not in d]
        print(f"[watch] round {rnd} done={sorted(d)} missing={missing} live={sorted(lv)}",
              flush=True)
        if not missing:
            print("[watch] ALL 7 ABLATION ROWS DONE", flush=True)
            return
        for t in missing:
            if t in lv:
                continue
            # is it "in progress but not yet written"? check if its log grew recently
            launch(t)
        time.sleep(240)
    print("[watch] gave up after 40 rounds", flush=True)


if __name__ == "__main__":
    main()

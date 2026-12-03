#!/bin/bash
# Wait for the three extra baselines to finish on both domains, then merge
# their per-model JSONs and re-run the checkpoint verification + paired
# tests.  The main table is rebuilt manually afterwards (verdicts must be
# inspected first).
set -u
cd /data/wpb/Mobi++/代码_优化版 || exit 1

echo "[pipeline] waiting for trainers ..."
while pgrep -f "scripts\.train_baselines_ref" > /dev/null; do
    sleep 60
done
echo "[pipeline] trainers done at $(date '+%F %T')"

/home/wpb/mem_repro/.venv/bin/python -m scripts.merge_extra_baselines
echo "[pipeline] merge rc=$?"

/home/wpb/mem_repro/.venv/bin/python -m scripts.verify_sig_B
echo "[pipeline] verify rc=$? at $(date '+%F %T')"

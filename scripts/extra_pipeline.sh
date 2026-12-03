#!/bin/bash
set -u
cd "$PWD" || exit 1

echo "[pipeline] waiting for trainers ..."
while pgrep -f "scripts\.train_baselines_ref" > /dev/null; do
    sleep 60
done
echo "[pipeline] trainers done at $(date '+%F %T')"

python -m scripts.merge_extra_baselines
echo "[pipeline] merge rc=$?"

python -m scripts.verify_sig_B
echo "[pipeline] verify rc=$? at $(date '+%F %T')"

#!/bin/bash
# Chain: wait for the first extra batch (FMLPRec/FDSA/CL4SRec), then launch
# the three WSDM additions (STOSA / SINE / DuoRec) on both domains, wait,
# merge all per-model JSONs, and re-run the checkpoint verification.
set -u
cd /data/wpb/Mobi++/代码_优化版 || exit 1

echo "[chain] waiting for batch 1 ..."
while pgrep -f "scripts\.train_baselines_ref" > /dev/null; do sleep 30; done
echo "[chain] batch 1 done at $(date '+%F %T')"

for dom in amazon_books yelp18; do
  for m in STOSA SINE DuoRec; do
    nohup /home/wpb/mem_repro/.venv/bin/python -m scripts.train_baselines_ref \
      --domain "$dom" --models "$m" \
      --out "results/focused_internal/extra_${m}_${dom}.json" \
      > "/data/wpb/Mobi++/原始数据/extra_${m}_${dom}.log" 2>&1 &
    echo "[chain] launched $m/$dom pid=$!"
    sleep 2
  done
done

echo "[chain] waiting for batch 2 ..."
while pgrep -f "scripts\.train_baselines_ref" > /dev/null; do sleep 60; done
echo "[chain] batch 2 done at $(date '+%F %T')"

/home/wpb/mem_repro/.venv/bin/python -m scripts.merge_extra_baselines
echo "[chain] merge rc=$?"
/home/wpb/mem_repro/.venv/bin/python -m scripts.verify_sig_B
echo "[chain] verify rc=$? at $(date '+%F %T')"

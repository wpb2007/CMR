#!/bin/bash
PY=python
L=results/focused_internal/logs
cd "$PWD" || exit 1
mkdir -p "$L"
MODELS="SASRec,GRU4Rec,BERT4Rec,STAMP,CaSAR,FAME,SimDiffRec"
echo "[BASE] start $(date)" >> $L/run_baselines.log

run_domain() {
  local dom=$1
  local chunks=("SASRec,GRU4Rec,STAMP" "BERT4Rec,CaSAR" "FAME,SimDiffRec")
  for attempt in 1 2 3; do
    local pids=""
    local k=0
    for ch in "${chunks[@]}"; do
      k=$((k+1))
      $PY -m scripts.train_baselines --domain $dom --models "$ch" \
        > $L/base_${dom}_c${k}_a${attempt}.log 2>&1 &
      pids="$pids $!"
    done
    wait $pids
    local missing=$($PY - <<PYEOF
import json,os
done=set()
p="results/focused_internal/main_baselines.json"
if os.path.exists(p):
    for r in json.load(open(p)):
        if r["domain"]=="$dom": done.add(r["model"])
allm="$MODELS".split(",")
print(",".join(m for m in allm if m not in done))
PYEOF
)
    echo "[BASE] $dom attempt $attempt missing='$missing' $(date)" >> $L/run_baselines.log
    [ -z "$missing" ] && { echo "[BASE] $dom all done $(date)" >> $L/run_baselines.log; return 0; }
    IFS=',' read -ra MISS <<< "$missing"
    chunks=()
    for k in 0 1 2; do
      ch=""
      for ((i=k; i<${#MISS[@]}; i+=3)); do ch="$ch,${MISS[$i]}"; done
      [ -n "$ch" ] && chunks+=("${ch#,}")
    done
  done
  echo "[BASE] $dom FAILED after retries $(date)" >> $L/run_baselines.log
}

run_domain amazon_books
run_domain yelp18
echo "[BASE] END $(date)" >> $L/run_baselines.log

#!/bin/bash
# Parameter grid at the R=2 base (books). Base = R2 / T0.15 / B256 / g0.73 / 2L / d0.1.
PY=/home/wpb/mem_repro/.venv/bin/python
L=/data/wpb/Mobi++/原始数据
cd /data/wpb/Mobi++/代码_优化版 || exit 1
BASE="--T 0.15 --g 0.9 --R 2 --B 256"
run() { local name=$1; shift; $PY -m scripts.train_main_v3 --name "$name" --strategy content $BASE "$@" > $L/gR2_${name}.log 2>&1; }
declare -a JOBS=(
  "R2_B64 --B 64|R2_B128 --B 128|R2_B512 --B 512"
  "R2_T01 --T 0.1|R2_T02 --T 0.2|R2_T03 --T 0.3"
  "R2_g05 --g 0.0|R2_g079 --g 1.3|R2_E40 --epochs 40"
  "R2_E80 --epochs 80|R2_L4 --layers 4|R2_D30 --dropout 0.3"
  "R2_R3 --R 3|R2_R5 --R 5|R2_R10 --R 10"
  "R2_uniform --uniform_w"
)
echo "[GRID-R2] start $(date)" >> $L/run_grid_v3_r2.log
for wave in 0 1 2 3 4 5; do
  pids=""
  IFS='|' read -ra CELLS <<< "${JOBS[$wave]}"
  for c in "${CELLS[@]}"; do
    name=${c%% *}; rest=${c#* }
    run "$name" $rest &
    pids="$pids $!"
  done
  wait $pids
  echo "[GRID-R2] wave $wave done $(date)" >> $L/run_grid_v3_r2.log
done
echo "[GRID-R2] END $(date)" >> $L/run_grid_v3_r2.log

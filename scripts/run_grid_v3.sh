#!/bin/bash
# Parameter grid for the NEW protocol (R=3, standard init, v3) -- books.
# Base = R3 / T0.15 / B256 / g0.73(init 0.9) / 2 layers / d0.1 / content.
PY=/home/wpb/mem_repro/.venv/bin/python
L=/data/wpb/Mobi++/原始数据
cd /data/wpb/Mobi++/代码_优化版 || exit 1
BASE="--T 0.15 --g 0.9 --R 3 --B 256"
run() {  # name  extra-args
  local name=$1; shift
  $PY -m scripts.train_main_v3 --name "$name" --strategy content $BASE "$@" \
      > $L/g3_${name}.log 2>&1
}
declare -a JOBS=(
  "g_B64 --B 64|g_B128 --B 128|g_B512 --B 512"
  "g_R2 --R 2|g_R5 --R 5|g_R10 --R 10"
  "g_T01 --T 0.1|g_T02 --T 0.2|g_T03 --T 0.3"
  "g_g05 --g 0.0|g_g079 --g 1.3|g_E40 --epochs 40"
  "g_E80 --epochs 80|g_L4 --layers 4|g_D30 --dropout 0.3"
  "g_uniform --uniform_w"
)
echo "[GRID] start $(date)" >> $L/run_grid_v3.log
for wave in 0 1 2 3 4 5; do
  pids=""
  IFS='|' read -ra CELLS <<< "${JOBS[$wave]}"
  for c in "${CELLS[@]}"; do
    name=${c%% *}; rest=${c#* }
    run "$name" $rest &
    pids="$pids $!"
  done
  wait $pids
  echo "[GRID] wave $wave done $(date)" >> $L/run_grid_v3.log
done
echo "[GRID] END $(date)" >> $L/run_grid_v3.log

#!/bin/bash
# Счёт К8-Л3: сначала вариант k (k12 ∥ kv, затем ku), потом kp. До 8 процессов. Готовые ячейки пропускаются, повторный запуск продолжает.
#   nohup bash docs/plany/xgb/tik/krug_8/zapusk_L3.sh > data/regen/gl3v/XGBTIK/log_k8/zapusk.log 2>&1 &
cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb || exit 1
export OMP_NUM_THREADS=1
LOG=data/regen/gl3v/XGBTIK/log_k8
mkdir -p $LOG
run() { python3 -m models_v2.gl3v.xgbtik.st27_run "$@"; }
for x in k kp; do
  run --cep ${x}12 --workers 6 --progress PROGRESS_st27_${x}12.txt > $LOG/${x}12.log 2>&1 &
  run --cep ${x}v --workers 2 --progress PROGRESS_st27_${x}v.txt > $LOG/${x}v.log 2>&1 &
  wait
  run --cep ${x}u --workers 8 --progress PROGRESS_st27_${x}u.txt > $LOG/${x}u.log 2>&1
done
echo "ВСЁ ГОТОВО $(date)"

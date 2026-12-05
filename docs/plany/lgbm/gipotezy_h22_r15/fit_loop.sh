#!/bin/bash
# Возобновляемый цикл обучений В21-CLOCK: процесс K из N, STAGES = fast | slow | all; каждая команда <= 9 минут (--budget 9), повтор, пока код возврата 3 (не всё готово).
# Запуск (из любого места): bash docs/plany/lgbm/gipotezy_h22_r15/fit_loop.sh K N STAGES   (K = 0..N-1; потоков LightGBM на процесс 1; всего процессов LightGBM листа <= 3)
R=/Users/nilysenok/Developer/PhD_Vol_trading_gl3v
K=${1:?K}; N=${2:?N}; ST=${3:-all}
cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm || exit 1
mkdir -p data/regen/gl3v_lgbm/h22k/clock
while true; do
  python3 -W ignore -m models_v2.gl3v.lgbm_h22k.clock --data-root "$R" --fit --stages "$ST" --worker "$K" --workers "$N" --budget 9 >> "data/regen/gl3v_lgbm/h22k/clock/fit_${ST}_w${K}.log" 2>&1
  rc=$?
  [ "$rc" -eq 3 ] || break
done
echo "worker $K ($ST) done rc=$rc $(date '+%F %T')" >> "data/regen/gl3v_lgbm/h22k/clock/fit_${ST}_w${K}.log"

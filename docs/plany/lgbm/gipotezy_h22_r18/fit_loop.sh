#!/bin/bash
# Возобновляемый цикл обучений H22-96 / H22-97 (540): процесс K из N, каждая команда <= 9 минут (--budget 9), повтор, пока код возврата 3 (не всё готово). H22-96 — первой.
# Запуск (из любого места): bash docs/plany/lgbm/gipotezy_h22_r18/fit_loop.sh K N   (K = 0..N-1; потоков LightGBM на процесс 1; всего процессов <= 5)
R=/Users/nilysenok/Developer/PhD_Vol_trading_gl3v
K=${1:?K}; N=${2:?N}
cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm || exit 1
mkdir -p data/regen/gl3v_lgbm/h22l
while true; do
  python3 -W ignore -m models_v2.gl3v.lgbm_h22l --data-root "$R" --fit --worker "$K" --workers "$N" --budget 9 >> "data/regen/gl3v_lgbm/h22l/fit_w${K}.log" 2>&1
  rc=$?
  [ "$rc" -eq 3 ] || break
done
echo "worker $K done rc=$rc $(date '+%F %T')" >> "data/regen/gl3v_lgbm/h22l/fit_w${K}.log"

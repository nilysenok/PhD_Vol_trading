#!/bin/bash
# Счёт К10-Л2. Проход 1 (dev, якоря 2017–2021), затем проход 2 (2022–2025; нужны отчёту, метрики по ним не считаются). В каждом проходе:
#   (1) T27o_0 для всех 13 опор (8 процессов);
#   (2) для двух опор — «выбранной» (строка «для деревьев выбрана» в krug_10/OPORY_K10_dev.csv) и st — цепочки: общие деревья (ov), деревья своей бумаги (o12), 0,25 поправки (ou);
#       обе опоры одновременно, по 4 процесса на опору (всего 8).
# Готовые ячейки пропускаются, повторный запуск продолжает.
#   nohup bash docs/plany/xgb/tik/krug_10/zapusk_L2.sh > data/regen/gl3v/XGBTIK/log_k10/zapusk.log 2>&1 &
#   готовность: python3 -m models_v2.gl3v.xgbtik.st32_run --opora lp62k,st --proverka   (имя выбранной опоры — python3 -m models_v2.gl3v.xgbtik.st32_run --vybrana)
cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb || exit 1
export OMP_NUM_THREADS=1
LOG=data/regen/gl3v/XGBTIK/log_k10
mkdir -p $LOG
echo $$ > $LOG/zapusk.pid
run() { python3 -m models_v2.gl3v.xgbtik.st32_run "$@"; }
V=$(run --vybrana) || { echo "в OPORY_K10_dev.csv нет строки «для деревьев выбрана» с именем одной из шести опор окна 62"; exit 1; }
ALL=$(python3 -c "from models_v2.gl3v.xgbtik.st32_opora import OPORY; print(','.join(OPORY))")
echo "выбранная опора: $V; все опоры: $ALL"
for g in dev rest; do
  echo "=== (1) T27o_0 всех 13 опор, $g: $(date)"
  run --opora $ALL --tolko-nol --gody $g --workers 8 --progress PROGRESS_st32_nol.txt > $LOG/nol_$g.log 2>&1
  for k in v 12 u; do
    echo "=== (2) цепочки *$k, опоры $V и st, $g: $(date)"
    for o in $V st; do
      run --opora $o --cep $o$k --gody $g --workers 4 --progress PROGRESS_st32_$o$k.txt > $LOG/$o${k}_$g.log 2>&1 &
    done
    wait
  done
done
echo "ВСЁ ГОТОВО $(date)"

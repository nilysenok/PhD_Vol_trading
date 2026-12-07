#!/bin/bash
# Счёт К9-Л2. Проход 1 (dev, якоря 2017–2021) для каждой названной опоры: (1) T26s_0, затем (2) цепочки связей q и c: общие деревья (sqv ∥ scv), деревья своей бумаги (sq12 ∥ sc12),
# 0,25 поправки (squ ∥ scu). Проход 2 (якоря 2022–2025, нужны отчёту; метрики по ним не считаются) — те же цепочки. До 8 процессов сразу (две параллельные цепочки по 4).
# Готовые ячейки пропускаются, повторный запуск продолжает. Опора называется по имени: k, g, m или "vybrana" — та, что названа в krug_9/OPORY_dev.csv (строка «для деревьев выбрана», второй столбец).
#   nohup bash docs/plany/xgb/tik/krug_9/zapusk_L2.sh k vybrana > data/regen/gl3v/XGBTIK/log_k9/zapusk.log 2>&1 &
#   nohup bash docs/plany/xgb/tik/krug_9/zapusk_L2.sh g > data/regen/gl3v/XGBTIK/log_k9/zapusk_g.log 2>&1 &     (досчитать (3) для одной опоры)
#   готовность: python3 -m models_v2.gl3v.xgbtik.st29_run --opora k --proverka
cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb || exit 1
export OMP_NUM_THREADS=1
LOG=data/regen/gl3v/XGBTIK/log_k9
mkdir -p $LOG
echo $$ > $LOG/zapusk.pid
run() { python3 -m models_v2.gl3v.xgbtik.st29_run "$@"; }
names=""
for s in ${*:-k}; do
  if [ "$s" = "vybrana" ]; then
    s=$(grep '^для деревьев выбрана' docs/plany/xgb/tik/krug_9/OPORY_dev.csv | cut -d, -f2)
    [ -z "$s" ] && { echo "в OPORY_dev.csv нет строки «для деревьев выбрана»"; continue; }
  fi
  names="$names $s"
done
for g in dev rest; do
  for s in $names; do
    echo "=== опора $s, $g: $(date)"
    run --opora $s --cep ${s}0 --gody $g --workers 8 --progress PROGRESS_st29_${s}0.txt > $LOG/${s}0_$g.log 2>&1
    for k in v 12 u; do
      run --opora $s --cep ${s}q$k --gody $g --workers 4 --progress PROGRESS_st29_${s}q$k.txt > $LOG/${s}q${k}_$g.log 2>&1 &
      run --opora $s --cep ${s}c$k --gody $g --workers 4 --progress PROGRESS_st29_${s}c$k.txt > $LOG/${s}c${k}_$g.log 2>&1 &
      wait
    done
  done
done
echo "ВСЁ ГОТОВО $(date)"

#!/bin/bash
# Счёт К11-Л2. Этап 0 (8 процессов): T28o_0 всех восьми опор (якоря 2017–2021, затем 2022–2025) и производные на `st` (деревья — готовые ячейки круга 10).
# Этап 1 (dev, якоря 2017–2021) и этап 2 (2022–2025; метрики по ним не считаются, ячейки нужны чтению А): две «полосы» по 4 процесса (всего 8):
#   A — lpc62g, lpc62m, lxc62g;  B — lpc62k, l0c62g, lxc62m. В каждой опоре: общие деревья, деревья своей бумаги, производные (общие, своей бумаги).
# Готовые ячейки пропускаются, повторный запуск продолжает; пока ряды опор не готовы (st35_run --gotovye), скрипт ждёт.
#   nohup bash docs/plany/xgb/tik/krug_11/zapusk_L2.sh > data/regen/gl3v/XGBTIK/log_k11/zapusk.log 2>&1 &
#   готовность: python3 -m models_v2.gl3v.xgbtik.st35_run --opora lpc62g,lpc62k,lpc62m,l0c62g,lxc62g,lxc62m,lpceg,st --proverka
cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb || exit 1
export OMP_NUM_THREADS=1
LOG=data/regen/gl3v/XGBTIK/log_k11
mkdir -p $LOG
echo $$ > $LOG/zapusk.pid
run() { python3 -m models_v2.gl3v.xgbtik.st35_run "$@"; }
ALL=lpc62k,lpc62g,lpc62m,l0c62g,lxc62g,lxc62m,lpceg,st
A=lpc62g,lpc62m,lxc62g
B=lpc62k,l0c62g,lxc62m
until [ "$(run --gotovye | wc -w)" -ge 8 ]; do echo "ждём ряды опор: готовы $(run --gotovye) $(date)"; sleep 120; done
echo "=== этап 0: T28o_0 восьми опор: $(date)"
run --opora $ALL --tolko-nol --gody vse --workers 8 --progress PROGRESS_st35_nol.txt > $LOG/nol.log 2>&1
echo "=== этап 0: производные на st: $(date)"
run --opora st --gody vse --workers 8 --progress PROGRESS_st35_st.txt > $LOG/st.log 2>&1
for g in dev rest; do
  echo "=== этап $g: полосы A и B: $(date)"
  run --opora $A --gody $g --workers 4 --progress PROGRESS_st35_A_$g.txt > $LOG/A_$g.log 2>&1 &
  run --opora $B --gody $g --workers 4 --progress PROGRESS_st35_B_$g.txt > $LOG/B_$g.log 2>&1 &
  wait
done
echo "ВСЁ ГОТОВО $(date)"

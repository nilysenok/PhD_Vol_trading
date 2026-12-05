#!/bin/bash
# Сторож (процесс не обучает, только спит): ждёт, пока завершатся три основных цикла fit_loop.sh K 3, и если все закончили успешно (rc=0 в журналах) — запускает 3 цикла контролей
# H22-71K / H22-72K (30 обучений, вне 540 и вне вердикта). Запуск: nohup bash docs/plany/lgbm/gipotezy_h22_r14/control_after.sh > /dev/null 2>&1 &
cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm || exit 1
while pgrep -f "fit_loop.sh [0-9] 3$" > /dev/null; do sleep 60; done
for k in 0 1 2; do
  tail -1 "data/regen/gl3v_lgbm/h22ic/fit_w${k}.log" | grep -q "done rc=0" || { echo "основной цикл $k завершился не rc=0 — контроли не запущены $(date '+%F %T')" >> data/regen/gl3v_lgbm/h22ic/control_after.log; exit 1; }
done
for k in 0 1 2; do nohup bash docs/plany/lgbm/gipotezy_h22_r14/fit_loop.sh $k 3 fit-control > /dev/null 2>&1 & done
echo "контроли запущены $(date '+%F %T')" >> data/regen/gl3v_lgbm/h22ic/control_after.log

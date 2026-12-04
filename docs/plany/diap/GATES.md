# GATES — S5/S6, этап 1, ветка gl3-v-diap, дирижёр, 04.12.2026

Команды — из корня копии `PhD_Vol_trading_gl3v_diap`.

## G1 — инвентаризация: код, сетки, параметры, прогнозы по подходам B, C, D
CHECK: python3 scripts/diap/check_l1.py
EXPECT: OK (все разделы есть, каждая ссылка файл:строка существует)
EVIDENCE: pending

## G2 — подход A воспроизведён из сохранённых позиций, расхождения показаны по бумагам и годам
CHECK: python3 scripts/diap/l2_metriki.py --check
EXPECT: OK; таблица «напечатано / воспроизведено / расхождение / причина» по S5 и S6 записана
EVIDENCE: pending

## G3 — подходы B, C, D воспроизведены на исходных прогнозах
CHECK: python3 scripts/diap/l2_metriki.py --check --podhody BCD
EXPECT: OK
EVIDENCE: pending

## G4 — число сделок и устойчивость Шарпа S5 к исключению сделок и бумаг
CHECK: python3 scripts/diap/l2_ustojchivost.py --check
EXPECT: OK; таблицы в docs/plany/diap/tables/
EVIDENCE: pending

## G5 — позиции S5/S6 A–D пересчитаны исходным кодом и совпали с сохранёнными
CHECK: python3 scripts/diap/pereschet.py --prognozy moex_volatility/results/final/strategies/data/vpred_aligned.parquet --sverka
EXPECT: OK; доля совпадения позиций по (стратегия, подход, бумага, год) записана
EVIDENCE: pending

## G6 — одна команда пересчёта принимает файл прогнозов; тесты и мутации зелёные
CHECK: python3 -m pytest tests/diap -q
EXPECT: passed, 0 failed
EVIDENCE: pending

## G7 — независимая проверка L2 и L3
CHECK: РУЧНОЙ — вердикты проверяющих в docs/plany/diap/P2_VERDIKT.md и P3_VERDIKT.md
EXPECT: оба «подтверждено» либо перечень расхождений, возвращённых авторам
EVIDENCE: pending

## G8 — отложенная выборка и чужие файлы не тронуты
CHECK: git diff --name-only gl3-v...HEAD | grep -v -E '^(docs/plany/diap/|scripts/diap/|tests/diap/)' | wc -l
EXPECT: 0
EVIDENCE: pending

## Реестр
закрыто 0 из 8; ABANDON: 0; pending: 8

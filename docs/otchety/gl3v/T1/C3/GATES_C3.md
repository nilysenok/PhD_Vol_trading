# GATES — Р2-C3T1, HAR-C h5/h22, kodir (автор T1), 27.11.2026

Порядок фактический: карточка (sha ea8fc9b6…) → код → `--known`, `--nest` до регистрации → регистрация 4 пар dev (14:20:38) → расчёт dev → решение → регистрация и расчёт full для h = 5 (14:21:01) → отчёты.

## G1 — карточка записана до регистрации и счёта; sha в коде и реестре совпадают
CHECK: python3 -W ignore -m models_v2.gl3v.t1c3.c3_check --card
EXPECT: card sha ok; все строки реестра T1/3 содержат card=<8 знаков sha>, ряд записан позже регистрации
EVIDENCE: `--card ok`, код 0 (проверено после расчёта dev и full; регистрация dev 14:20:38, ряды dev и full — позже)

## G2 — известный ответ признаков на синтетике (C = RV − J; при J ≡ 0 HAR-C = K6x0; контроль сохраняет множество значений D и равен D, сдвинутой на 22 строки; сдвиг 0 даёт HAR-C)
CHECK: python3 -W ignore -m models_v2.gl3v.t1c3.c3_check --known
EXPECT: ok, 0 расхождений
EVIDENCE: `--known ok`, код 0. Мутанты в памяти (scratchpad `c3mut/mut_check.py`): «ln C сдвинут на строку вперёд» и «RV вместо C» — оба ловятся (`known()` непуст); мутант «сдвиг 0» ловится внутри `known()`

## G3 — PIT признаков: подмена панели после даты t не меняет строку t
CHECK: python3 -W ignore -m models_v2.gl3v.t1c3.c3_check --known
EXPECT: входит в G2 (проверка «PIT»)
EVIDENCE: `--known ok`; мутант «ln C вперёд» даёт провал

## G4 — копия цикла расчёта воспроизводит K6x0 и B0 цикла 2 побитно (вложение)
CHECK: python3 -W ignore -m models_v2.gl3v.t1c3.c3_check --nest
EXPECT: K6x0 и B0, h = 5, 22: побитно равны рядам T1-C2-*
EVIDENCE: `--nest ok`, код 0

## G5 — регистрация до счёта: запуск незарегистрированной пары отказывает до расчёта
CHECK: python3 -W ignore -m models_v2.gl3v.t1c3.c3_check --known
EXPECT: входит в G2 (проверка отказа до расчёта: движок не вызван, файла нет)
EVIDENCE: `--known ok`

## G6 — dev строго: t_plus ≤ 31.12.2021, шаги 2016–2021, ровно 17 бумаг, пары зарегистрированы
CHECK: python3 -W ignore -m models_v2.gl3v.t1c3.c3_check --real
EXPECT: ok для 4 рядов
EVIDENCE: `--real ok`, код 0

## G7 — отчёт пересобирается из рядов и таблиц, --check не пишет, неизвестный флаг — отказ без записи
CHECK: python3 -W ignore -m models_v2.gl3v.t1c3.c3_report --check; python3 -W ignore -m models_v2.gl3v.t1c3.c3_report --chek
EXPECT: ok, код 0; второй — «флаги: …», код 2, mtime C3_DEV.md не изменился
EVIDENCE: `ok`, код 0; `--chek` и `c3_run --regg`: код 2, mtime файла прежний (14:22:58)

## G8 — решение по условиям 1–6 с числами в отчёте; full — только если принято
CHECK: python3 -W ignore -m models_v2.gl3v.t1c3.c3_report --check
EXPECT: decision.json совпадает с пересчётом; C3_FULL.md есть тогда и только тогда, когда принято
EVIDENCE: `ok`; принято h = 5, не принято h = 22 (условие 6); C3_FULL.md есть, строк full в реестре — 1 (h = 5)

## ABANDON
нет

## Реестр
закрыто 8 из 8; ABANDON: 0; pending: 0

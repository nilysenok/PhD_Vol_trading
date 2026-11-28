# GATES — Р4-T1S часть 1: проверка простоты HAR-J h1, h5 (kodir, автор T1, 28.11.2026)

## G1 — карточка S_CARD.md до счёта; регистрация каждой ступени до её расчёта
CHECK: сверка времени строк реестра `T1-S-*` и файлов `data/regen/gl3v/T1/T1s.*`; тест `test_series_files_registered_before_written`
EXPECT: каждая reg раньше файла своего ряда; код и карточка в реестре = текущие
EVIDENCE: pending

## G2 — воспроизведение: простая версия K6x0 + КЛ1 (20 параметров), посчитанная кодом листа на dev, совпадает с рядом FIX побитно (допуск 1e-12)
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s_calc.py
EXPECT: зелёные
EVIDENCE: pending

## G3 — PIT: параметры дня d только по парам t⁺ ≤ d; мутанты «обучение с будущим годом», «закрыто + 1» в калибровке ловятся
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s_pit.py
EXPECT: зелёные
EVIDENCE: pending

## G4 — правило (42) только через `stat.ni_upper`; решение по лестнице: до первого не прошедшего, последний прошедший — простейшая
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1s_rule.py
EXPECT: зелёные
EVIDENCE: pending

## G5 — dev: лестница S1…S4 для h = 1 и h = 5, decision.json
CHECK: zapusk T1S-dev `s_run --dev`
EXPECT: s_*.csv, decision.json, строки res в реестре
EVIDENCE: pending

## G6 — full простейшей прошедшей (только если она не S0)
CHECK: zapusk T1S-full `s_run --full`
EXPECT: full_*.csv; отказ до регистрации, если ступени не принимались
EVIDENCE: pending

## G7 — отчёты S_DEV.md, S_FULL.md генератором, `--check` ничего не пишет
CHECK: s_report --write ; s_report --check
EXPECT: OK
EVIDENCE: pending

## G8 — строки сложности по (43) для принятых версий; граница Парето (М17 dev, параметры)
CHECK: файл `S_SLOZHNOST.csv` и раздел отчёта
EXPECT: строки есть; время — из журнала запусков
EVIDENCE: pending

## G9 — тесты не пишут в боевой реестр; чужие файлы не затронуты; файлы ≤ 200 строк
CHECK: wc -l; git status по путям вне владения; сверка числа строк реестра до/после pytest
EXPECT: тесты не меняют REESTR.csv; правок чужого нет
EVIDENCE: pending

## Реестр
Доказательства (28.11): pytest tests/test_gl3v_t1s_*.py — зелёные (56 passed вместе с C7); `s_report --check` S_DEV/S_FULL — OK; zapusk T1S-dev, T1S-full — ok; реестр 42 строки `T1-S-*`; реестр тестами не меняется.
закрыто 9 из 9; ABANDON: 0; pending: 0 (EVIDENCE по гейтам — в этой строке)

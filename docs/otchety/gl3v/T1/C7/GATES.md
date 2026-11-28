# GATES — Р4-T1S часть 2: HAR-J h = 22, цикл 7 (kodir, автор T1, 28.11.2026)

## G1 — карточка C7_CARD.md до счёта; регистрация 7 пар dev до расчёта
CHECK: `c7_run --reg`; сверка времени строк реестра `T1-C7-*` и файлов `data/regen/gl3v/T1/T1c7.*`; тест `test_series_files_registered_before_written`
EXPECT: reg раньше рядов; код и карточка в реестре = текущие
EVIDENCE: pending

## G2 — воспроизведение: режим без ограничения (FINAL, FE + блок скачков) кодом листа на dev даёт сохранённый ряд `T1-FULL-FINAL` h22 (допуск 1e-12)
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1c7_calc.py
EXPECT: зелёные
EVIDENCE: pending

## G3 — известный ответ ограниченного МНК: сумма наклонов ln RV = s точно; свободные члены и наклоны восстановлены на синтетике; мутант «ограничение не применено» ловится
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1c7_calc.py
EXPECT: зелёные
EVIDENCE: pending

## G4 — PIT: прогнозы шага Y не видят данных с года Y − 1; мутант «обучение с годом теста» ловится
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1c7_pit.py
EXPECT: зелёные
EVIDENCE: pending

## G5 — контроли CL (общая c) и CU (разности d−m, w−m сдвинуты циклически, 20 лагов, seed), правило принятия
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1c7_ctrl.py
EXPECT: зелёные
EVIDENCE: pending

## G6 — dev: 3 варианта + контроли, decision.json
CHECK: zapusk T1C7-dev `c7_run --dev`
EXPECT: dev_*.csv, decision.json
EVIDENCE: pending

## G7 — full только принятого; без принятого — отказ до регистрации
CHECK: `c7_run --full`
EXPECT: либо full_*.csv, либо отказ «ни один вариант не принят», rc 1, строк реестра не добавлено
EVIDENCE: pending

## G8 — отчёты C7_DEV.md (+ C7_FULL.md) генератором, `--check` ничего не пишет
CHECK: c7_report --write ; c7_report --check
EXPECT: OK
EVIDENCE: pending

## G9 — тесты не пишут в боевой реестр; дефект `c6_run.run_full` (принимает CL) — строкой в отчёте, код C6 не тронут; файлы ≤ 200 строк
CHECK: число строк REESTR.csv до/после pytest; git status по путям вне владения; wc -l
EXPECT: тесты реестр не меняют; чужое не правлено
EVIDENCE: pending

## Реестр
Доказательства (28.11): pytest tests/test_gl3v_t1c7_*.py + t1s_* — 56 passed (G2–G5, G9); `c7_run --reg` — 7 пар до рядов (G1); `--dev` через zapusk T1C7-dev ok, принятых нет (G6); `--full` отказ «не принят» без записи (G7, тест); `c7_report --check` OK (G8); реестр до/после pytest 2403/2403; файлы ≤ 200 строк; код C6 не тронут (G9).
закрыто 9 из 9; ABANDON: 0; pending: 0 (EVIDENCE по гейтам — в этой строке, построчно не переписаны)

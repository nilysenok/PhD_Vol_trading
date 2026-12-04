# GATES — HARJ-DEFEKT (правило дня с дефектом, пары h = 1, 5, 22, скан 17 бумаг), 04.12.2026

Закрыто 7 из 7. Команды — из корня копии `PhD_Vol_trading_gl3v_harj`.

## G1 — правило находит ровно один дефектный день
CHECK: `python3 -m models_v2.gl3v.harj_defekt --write | head -1`
EXPECT: «дней-дефектов … — 1»
EVIDENCE: `Итог: дней-дефектов по правилу |ln(close_t/close_(t−1))| > ln 5 — 1; кандидатов сверх правила — 137 (дефект: 0, рыночное движение: 115, неясно: 22).`

## G2 — PARY.csv: по 23 пары на h = 1, 5, 22; сверка с `harj_k2`
CHECK: `python3 -m pytest tests/test_gl3v_harj_defekt_real.py -q -k "numbers or k2"`
EXPECT: passed (23/23/23, окна и цели IRAO пересчитаны независимо, ключи h1, h5 равны `harj_k2.defect.bad_pairs`, SKAN.csv круга 2 — тот же день и 23)
EVIDENCE: `24 passed` по всем трём файлам тестов (последний прогон; отдельный `-k` не запускался).

## G3 — SKAN_17.csv и раздел в PRAVILO.md по всем 17 бумагам, до 31.12.2025
CHECK: `python3 -m pytest tests/test_gl3v_harj_defekt_real.py -q -k "2026"`
EXPECT: passed (в трёх выходах нет строки «2026-»)
EVIDENCE: входит в `24 passed`.

## G4 — известный ответ на синтетике (консолидация найдена, обвал нет; пары h1/h5/h22; края ряда)
CHECK: `python3 -m pytest tests/test_gl3v_harj_defekt_known.py -q`
EXPECT: passed
EVIDENCE: `12 passed` (входит в `24 passed`).

## G5 — мутанты ловятся: окно 21, цель не проверена, порог ln 1,5, перепутанный знак; пустая лента, нулевой объём
CHECK: `python3 -m pytest tests/test_gl3v_harj_defekt_mut.py -q`
EXPECT: passed
EVIDENCE: `6 passed` (входит в `24 passed`).

## G6 — `--check` не пишет и сверяет выходы с пересборкой
CHECK: `python3 -m models_v2.gl3v.harj_defekt --check`
EXPECT: `ok`, время изменения файлов не меняется (тест `test_check_writes_nothing`)
EVIDENCE: `ok`.

## G7 — размер и данные
CHECK: `wc -l models_v2/gl3v/harj_defekt/*.py | tail -1; git status --short data docs/plany/harj/K2 models_v2/gl3v/harj_k2 | grep -v '^??'`
EXPECT: ≤ 500 строк; нет изменённых отслеживаемых файлов в `data/`, `harj_k2`, `K2`
EVIDENCE: `329 total`; второй вывод пуст (новые файлы только в `harj_defekt/`, `tests/test_gl3v_harj_defekt_*.py`, `docs/plany/harj/DEFEKT/`).

## Реестр
Закрыто 7 из 7. ABANDON: нет. Отступление: пороги скана (≥ 4 бумаг двигались так же, RV > 10 медиан у ≥ 4 других, возврат цены ±15 % за 5 строк, уровень после/до в пределах ln 0,25) — мои, задание их не называло; вывод по строке — эвристика, не доказательство.

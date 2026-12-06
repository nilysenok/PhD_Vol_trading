# GATES — Ц2б (отбор и точка входа `poschitat`), kodir, 06.12.2026

Контракт: `docs/plany/diap/C_KONTRAKT.md` (2.3, 2.4 стыки 17 и 20, раздел 3 п. 6, 9, 10; Т2.5, Т2.10, Т2.11). Стык с Ц2а — `zadaniya/C1_C2_C3_dvizhok.md`. Рабочий каталог — `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap`. Скрипты проверки (вне репозитория): `<scratchpad>/mutacii_c2b.py`, `schetchik.py`, `real_run.py`.

## G1 — файлы владения есть, каждый ≤ 500 строк, функции ≤ 60 строк
CHECK: python3 schetchik.py scripts/diap/c_otbor.py scripts/diap/c_dvizhok.py tests/diap/test_c_otbor.py tests/diap/test_c_dvizhok.py
EXPECT: четыре файла; максимум файла ≤ 500; максимум функции ≤ 60
EVIDENCE: c_otbor.py 105 строк (длиннейшая vybor_kandidatov 32); c_dvizhok.py 224 (poschitat 28); test_c_otbor.py 242 (_etalon 26); test_c_dvizhok.py 414 (_pozicii 51). Код возврата 0.

## G2 — свои тесты проходят
CHECK: python3 -m pytest tests/diap/test_c_otbor.py tests/diap/test_c_dvizhok.py -q
EXPECT: 0 failed
EVIDENCE: 143 passed in 31.99s (последний прогон; файлы Ц1 и Ц2а на месте, тесты идут и на подменах, и на настоящих модулях)

## G3 — каждая мутация «М:» (Т2.5, Т2.10, Т2.11 и мутации порядка сборки) роняет тест
CHECK: python3 mutacii_c2b.py (копия c_*.py во временном каталоге, одна замена, pytest двух файлов с C_DIAP_SKRIPTY)
EXPECT: во всех строках «упал: да»
EVIDENCE: 20 мутаций (M1–M19, M13a/b), все «да»; таблица — `C2b_OTCHET.md`. Т2.5 на уровне движка сам ловит M1, M2 (тест `test_T25_vybor_porcha_v_pervyj_den_perioda`), M14.

## G4 — прогон `poschitat` на настоящем рынке разработки (S5, S6 по умолчаниям; режим razrabotka)
CHECK: python3 real_run.py (c_dannye.zagruzit("razrabotka","H1") → poschitat)
EXPECT: максимум даты ≤ 2021-12-30; время и число сделок напечатаны
EVIDENCE: max vremya 2021-12-30 18:00, 291 751 строка; S5 — 19 805 сделок, S6 — 268 сделок (+ допуск 62, vybor S5 19 540, top_n=3 S6 238). Режим proverka не вызывался.

## G5 — время против раздела 6 контракта (H1 ≤ 1 с на вариант; `vybor` — × число кандидатов, `dopusk_bumagi` — × 2)
CHECK: то же, что G4
EXPECT: время записано
EVIDENCE: второй прогон (после прогрева numba): S5 0,06 с; S6 0,04 с; S6+допуск 0,06 с; S5 + vybor (2 кандидата) 0,13 с. Первый прогон включает компиляцию ядра (не измерялся отдельно — см. отчёт).

## G6 — рабочая копия: только файлы владения Ц2б (чужие строки — перечислить, чьи)
CHECK: git status --short | grep -E "c_otbor|c_dvizhok|GATES_C2b|C2b_OTCHET"
EXPECT: только мои файлы
EVIDENCE: ?? scripts/diap/c_otbor.py, ?? scripts/diap/c_dvizhok.py, ?? tests/diap/test_c_otbor.py, ?? tests/diap/test_c_dvizhok.py, ?? docs/plany/diap/GATES_C2b.md, ?? docs/plany/diap/C2b_OTCHET.md; остальные `??` в `scripts/diap/c_*.py`, `tests/diap/test_c_*` — файлы Ц1, Ц2а, Ц3 других кодеров, `docs/plany/diap/*` — дирижёра

## G7 — сквозные тесты на настоящих модулях Ц2а (Т2.5 на случайных вариантах: top_n, dopusk_bumagi, vybor)
CHECK: python3 -m pytest tests/diap/test_c_dvizhok.py -q -k "nastoyashchie"
EXPECT: passed (не skipped)
EVIDENCE: все параметры `nastoyashchie` — passed (внутри 143 passed G2); `python3 -m pytest tests/diap -q -k test_c_` → 379 passed, 1088 deselected

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0

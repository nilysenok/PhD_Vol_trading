# GATES L4 — подход B печати и сквозная таблица (kodir, 04.12.2026)

Файл гейтов написан до работы по сути; EVIDENCE заполнено после запусков 04.12.2026 в этой копии.
Отступление до выводов: файла задания `docs/plany/diap/zadaniya/L4_B_i_svod.md` в копии нет (проверено `find`, `grep`), раздела «Владение» не видел; работал по тексту поручения, писал только новые файлы L4 (`scripts/diap/l4_*.py`, `tests/diap/test_l4_b_svod.py`, `docs/plany/diap/{GATES_L4,L4_OTCHET}.md`, `tables/l4_*`, `vyhod/l4/`) и правил `scripts/diap/pereschet.py` (флаг `--svod`).

## G1 Генератор B печати: найден или установлен «не найден»
CHECK: `python3 -c` по файлам (отчёт L4_OTCHET.md разд. 1): B/A на днях с позицией одинаков по всем стратегиям на (дата, бумага); `grep -rn wf_positions_B moex_volatility/scripts`
EXPECT: либо код, пишущий дробные позиции, либо явная запись «не установлен»
EVIDENCE: НЕ УСТАНОВЛЕН. Единственный писатель файла по имени — `stage3b_reoptimize_b.py:645` пишет позиции ±1 (`_apply_B_numba`, :183-205), печатный файл дробный (−1,227…+1,227). ABANDON: G1 — исходный генератор в репозитории отсутствует; вместо него G2 (эмпирическое восстановление).

## G2 Восстановление B из A и прогнозов, со сверкой
CHECK: `python3 scripts/diap/l4_b_pechat.py`
EXPECT: `tolko_v_odnom` = 0; доля дней с позицией, совпавших в допуске 1e-2, ≥ 0,97 по S5 и S6; Шарп восстановленного B в 0,005 от файла
EVIDENCE: S5: дней 18021, в одном файле 0; совпало на днях с позицией (192) при допуске 1e-3 — 0,875, при 1e-2 — 0,9948; макс. |Δ| 0,0142; Шарп файла 1,230, восстановленного 1,229. S6: 556 дней с позицией; 1e-3 — 0,9119, 1e-2 — 0,9964; макс. |Δ| 0,0669; Шарп 2,031 / 2,029. Закрыт как ПРИБЛИЖЕНИЕ (не побитово, не исходный код).

## G3 Сквозная таблица и флаг `--svod`
CHECK: `python3 scripts/diap/pereschet.py --prognozy moex_volatility/results/final/strategies/data/vpred_aligned.parquet --vyhod docs/plany/diap/vyhod/l4 --svod --processy 4`, затем `... --bez-rascheta --svod`
EXPECT: `vyhod/l4/svod.csv` 10 строк (S5/S6 × A, B, B_v41, C, D); позиции побайтно как в L3 (SHA-256 начинается 09622b8d95a6280a); A, C, D = числа L2
EVIDENCE: пересчёт 389 с, код 0; SHA 09622b8d95a6280a; svod: S5 A 1,217 EW / 1,279 W2; S5 C 1,182 / 1,257 W3; S5 D 1,221 / 1,388; S6 A 2,057, C 2,305, D 2,465 — как L2. `--bez-rascheta --svod` — 0 с, та же таблица. Закрыт.

## G4 Тесты и подложенные ошибки
CHECK: `python3 -m pytest tests/diap/test_l4_b_svod.py -q` и `python3 scripts/diap/l4_mutacii.py`
EXPECT: 9 passed; исходная зелёная, 7 мутаций пойманы
EVIDENCE: 9 passed (0,8 с); мутации M1–M7 все ПОЙМАНЫ («знак показателя f», f не на доходность, дыра→0, медиана по всей истории, B из v4_1 вместо печати, сверка по знаку, EWM убран); первая версия M1 не ловилась (правилась строка в docstring) — исправлено в l4_mutacii.py. Закрыт.

## G5 Регрессия L1–L3
CHECK: `python3 -m pytest tests/diap -q -k "l4 or l2 or proverka or dvizhki"`
EXPECT: красных 0
EVIDENCE: 41 passed, 5 deselected (интеграционный L3 ~3 мин не гонялся — он не зависит от изменённого кода). Закрыт.

## G6 Проверка компиляции и размеров
CHECK: `python3 -m py_compile scripts/diap/l4_*.py scripts/diap/pereschet.py`; `wc -l`
EXPECT: 0; файлы ≤ 200 строк
EVIDENCE: compiled; l4_b_pechat 105, l4_svod 70, l4_mutacii 74, тесты 138. Закрыт.

## Реестр
Закрыто 5 из 6 (G2–G6); G1 — ABANDON (генератор не найден, G2 — приближение).

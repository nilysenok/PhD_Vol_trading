# S-T-FIX — правка по независимой проверке — kodir (автор правки), 12.11.2026 22:40 по date

Блок владельца: Ж-262, Ж-263 (квитанции выданы: да, 21:29, 21:36)

## Цель
Исправить три находки независимой проверки (`docs/otchety/harj_struct/S_TL_VERIFY.md`, находки 1, 2+3, 4) так, чтобы тесты тестировщика `tests/test_s18_t_walk_cli.py`, `tests/test_s18_t_eval_name.py`, `tests/test_s18_t_doc_fix.py` (сейчас 6 xfail strict) стали XPASS — метки снимет тестировщик, тесты не трогать.
1. `models_v2/s18/t_walk_chk.py` (и `t_walk_fchk.py`, если нужно): PIT-проверка `check_pit` (CLI `t_walk --check-pit`) должна идти через `t_walk.walk_variant` (тот же путь, что боевой прогон), а не через `fit_month` напрямую — чтобы ловить «закрыто + 1» и «T_b включает V_b» внутри `walk_variant` (T-M5, T-M15). Ряды `T/*.parquet` не перезаписывать: проверка только читает (sha до и после).
2. `models_v2/s18/t_eval.py`: `REPORT` → `S_TL_REPORT.md`; docstring без имён `S_T_*` прежнего этапа; `models_v2/s18/t_doc.py` docstring — то же. Таблицы `S_TL_*.csv` и ключ `S.T.eval` не меняются (`t_eval --check` rc 0 без перезаписи).
3. Генератор отчёта (`t_doc*.py`): в разд. 0 назвать обе причины W.G6 (б) — калибровку m процедуры R и сжатие сеткой λ ≥ 10⁻³ (числа — из `S_TL_VERIFY.md`, находка 2: без шума 0,216 при λ = 0 и m; 0,03 при λ ≥ 10⁻³ и m; 0,08 при m = 1; δ = 0,500 при λ = 0, m = 1; при шуме δ неидентифицируем и при λ = 0) с указанием источника «независимая проверка»; в выводе (T-DEC) — фраза «компонент практически не сдвигает прогноз: |ln(C_T/C_R)| по квантилям 1–99 % ≤ <число из S_TL_DEC.csv>»; оговорка, что отрицательный Δ (−0,0002 %) — формальный, не содержательное улучшение; H-T1 и набор Б выполнены тривиально. Числа — только из таблиц/файлов кодом; цитата чисел из `S_TL_VERIFY.md` допустима, если генератор читает их из этого файла (не вписывать в код). Перегенерировать `S_TL_REPORT.md`; таблицы не меняются.

## Владение
- `models_v2/s18/t_walk_chk.py`, `t_walk_fchk.py`, `t_eval.py`, `t_doc*.py`; `docs/otchety/harj_struct/S_TL_REPORT.md`; `docs/otchety/harj_struct/GATES_T_FIX.md`

## Гейты
`GATES_T_FIX.md`: F1 — `python3 -m pytest tests/test_s18_t_walk_cli.py tests/test_s18_t_eval_name.py tests/test_s18_t_doc_fix.py -q` → 6 XPASS(strict) (ожидаемо до снятия меток) и остальные passed; F2 — `t_walk --check-pit`, `t_walk --check`, `t_eval --check`, `t_doc --check` rc 0, sha `T/*.parquet`, `S_TL_*.csv`, CHECKPOINT до и после равны; F3 — `python3 -m pytest tests/test_s18_t_*.py -q` (кроме падений XPASS из F1) — прочее passed.

## Правила
`.claude/rules/polnota.md`, `orkestratsiya.md`, `proverka.md`, `pravki.md` (хирургические правки). `tests/` не трогать. Команды: без `python3 -c`, без `2>&1`, без `/dev/null`, без heredoc с записью в файл; файлы — только Write/Edit. Блоки владельца — только в main (Ж-115). Хук остановки может ругаться на XPASS(strict) — это ожидаемо; закончить и доложить.

## Отчёт
≤ 300 слов, «закрыто N из M», команды.

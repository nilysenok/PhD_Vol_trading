# GATES Т-В (Ж-308, AB): тесты оценки и отчёта — `dab_eval_t.py`, `dab_eval.py`, `dab_doc.py`

Автор — тестировщик Т-В, 24.11.2026, 12:15–12:33 по `date`. Модули не меняются. Seeds мира 49900…49902 (+49903 для помесячных оценок). Реальных rv/потерь нет, боевых AB_*/CHECKPOINT/ALL_TRIALS не создаётся; запись — только во временные корни scratchpad `tv/`. Мутанты — копии модулей в scratchpad (якорь не найден или найден не один раз — RuntimeError, не «поймано»).

Общая команда: `cd /Users/nilysenok/Desktop/Старое/PhD_Vol_trading && python3 -W ignore -m pytest -q tests/test_s18_dab_eval*.py tests/test_s18_dab_doc*.py`.

| id | результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | `main_rows`: известный ответ (Δ, Δ %, p DM своей формулой Ньюи–Уэста, Холм 12, p_N), совпадающие ряды, ветки вердикта R1; мутанты № 103, 125, 140, 178, 193, база %, 24.02.2022 | `pytest tests/test_s18_dab_eval_t_main.py` | passed | 29 passed |
| G2 | `act`/`mult`/`bound_rows`/`coef`: известный ответ, тождества, ничья, знак по потерям, I = 1/I = 0; мутанты | `pytest tests/test_s18_dab_eval_t_act.py` | passed | 38 passed → 39 после мутанта «знаменатель Q_W9» (общий прогон ниже) |
| G3 | `years`: Σ c_p = Δ, 22 лучших СВОИ, срезы R1–R4; мутанты | `pytest tests/test_s18_dab_eval_t_years.py` | passed | 17 passed |
| G4 | `answers`: ветки 1а–1ж, 2а–2г, уровни, направление по среднему; мутанты | `pytest tests/test_s18_dab_eval_t_ans.py` | passed | 27 passed |
| G5 | `registered`, `compute/write/check`: N из ключа, ключ до таблиц с p, отказ до записи, `--check` читает, согласованная подмена (№ 182 б); мутанты | `pytest tests/test_s18_dab_eval_io.py` | passed | 32 passed |
| G6 | `dab_doc`: первая строка/таблица/статус, `scan_words`, `check`, `verified` (реестр, не проза), `_head_of`, `typed_numbers`; мутанты | `pytest tests/test_s18_dab_doc.py` | passed | 47 passed |
| G7 | сторож боевых артефактов (снимок sha, `s18_dab_helpers.guard`), файлы ≤ 500 строк, py_compile | `wc -l tests/*dab_eval* tests/*dab_doc*`; `py_compile` | ≤ 500 | максимум 301 строка; compiled; боевых `AB_*` 0 |
| G8 | общий прогон ≤ 5 минут | `pytest -q tests/test_s18_dab_eval*.py tests/test_s18_dab_doc*.py` | passed | 191 passed in 60.90s |

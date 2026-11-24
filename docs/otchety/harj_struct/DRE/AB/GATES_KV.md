# GATES К-В (Ж-308, AB): dab_eval_t.py, dab_eval.py, dab_doc.py

Автор — кодер К-В, 24.11.2026. Все CHECK — с `PYTHONPATH=/Users/nilysenok/Desktop/Старое/PhD_Vol_trading`, синтетический корень и ряды — `scratchpad/kv/` (боевых CSV/MD не создаётся). Тесты в `tests/` пишет Т-В. Скрипты проверок: `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/kv/{synth,chk_tab,chk_ans,chk_eval}.py` (`B.TOL_THR` в процессе проверки снят: сверка порогов с OSNOVA — только для реальных рядов).

| id | результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | три файла ≤ 500 строк, компилируются | `wc -l`; `python3 -W ignore -m py_compile` | rc 0 | 270 / 186 / 192 строк; rc 0 |
| G2 | `main_rows`: R1–R12, Δ = Q_h − Q_b, p DM, Холм-12, p_N = min(1, N·p), вердикт только R1 с фразой | `chk_tab.py` | `G2 ok` | G2 ok |
| G3 | совпадающие ряды: NaN «ряды совпадают», в Холме p = 1 | `chk_tab.py` | `G3 ok` | G3 ok |
| G4 | `bound_rows` (A_K2/A_K3, A^ab из потерь, 2197) для AB-j, AB-a, AB-b, AB-c, RG-e | `chk_tab.py` | `G4 ok` | G4 ok |
| G5 | `act` (повышения/понижения по I, полезные/ошибочные/ничьи, G⁺ − L⁻ = Q_RG − Q, разложение), `mult`; отказ при изменении вне S | `chk_tab.py` | `G5 ok` | G5 ok |
| G6 | `coef` (помесячно, итоги, предел), `years` (без 22 лучших AB-j, срезы R1–R4, 24.02.2022) | `chk_tab.py` | `G6 ok` | G6 ok |
| G7 | `answers`: ветки 1а–1ж (три способа 1е), 2а–2г, уровни, направление по среднему | `chk_ans.py` | `G7 ok` | G7 ok, все ветки достижимы |
| G8 | `registered(cp)`: N только из `S.AB.registered`, отказ без ключа / n ≠ n_base + rows / ids / n_wide | `chk_eval.py` | `G8 ok` | G8 ok |
| G9 | `compute/write/check`: нет ключа `S.AB.eval` или ADMIT — отказ до записи; sha рядов/кода ≠ ключу — отказ; `check` читает и rc 0; подмена числа в CSV/отчёте ловится; иное содержимое — отказ до первой записи; CHECKPOINT/ALL_TRIALS неизменны | `chk_eval.py` | `G9 ok` | G9 ok |
| G10 | `dab_doc`: первая строка R1, статус проверки до первой таблицы, `scan_words`, `typed_numbers` = нет, `verified` (нет файла — «не выполнена»), `_head_of` без StopIteration, подпись «22 лучших для AB-j дат», без «%%» | `chk_eval.py`; `python3 -W ignore -m models_v2.s18.dab_doc` | `G9-G10 ok`; `typed_numbers: нет` rc 0 | оба совпали |
| G11 | CLI `--write | --check` под `__main__`; боевые файлы не созданы | `git status --short docs/otchety/harj_struct/DRE/AB data/regen/harj_struct/DRE` | только код/документы AB | нет AB_*.csv, AB_REPORT.md, ряда AB-*.parquet |

Не закрыто на реальных рядах (рядов AB нет): сверки STAT_PLAN разд. 9 с `DRE_HIST_T1.csv` / `RG_MAIN.csv` (`due_eval._ref_bad`), `dab_rule.real_bad`, `E.load("DR")` — коды написаны, выполнятся при первом `--write` координатора.

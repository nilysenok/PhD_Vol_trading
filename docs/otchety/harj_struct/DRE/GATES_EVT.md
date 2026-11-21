# GATES_EVT — тестировщик `models_v2/s18/dre_fwd_eval.py` (21.11.2026)

Файлы: `tests/s18_dre_fwd_eval_helpers.py`, `tests/test_s18_dre_fwd_eval_{syn,logic,real}.py`. Мутанты — копии модуля с одной подменой в `scratchpad/evt/`. Модуль и `data/*` не менялись (сторож real сверяет снимок до/после, класс № 204 г). Запись — только tmp (`--out`).
Запуск: `python3 -W ignore -m pytest tests/test_s18_dre_fwd_eval_syn.py tests/test_s18_dre_fwd_eval_logic.py tests/test_s18_dre_fwd_eval_real.py -q` (real ≈ 110 с).

## T1 — QLIKE и d¹, d², D^K2, D^K3, D̄ — известный ответ; сводка, A_b, nan при базе 0
CHECK: pytest syn::test_honest_module_passes[prop_ql|prop_status]; мутанты ql_inv, d1_sign, d2_sign, k_03, dbar_sum, a_k3_base
EXPECT: passed; все мутанты пойманы
EVIDENCE: syn 20 passed (мутанты ловятся)

## T2 — окно RV 10:00…18:40; сверка с rck побитно
CHECK: syn::prop_window (оракул на синтетике: бары 09:50, 18:50, вечер, вчерашний бар); real::test_rv_definition_equals_rck_bitwise_on_archive_pairs (10 последних пар rck, цепочка и независимый путь)
EXPECT: passed; мутанты win_1850, win_evening, win_premarket (синтетика), win_low590/nolow и D.T_TO=18:50 (реальные) пойманы
EVIDENCE: passed. Оговорка: `Src2.bars` сам обрезает сессию на 18:40, поэтому верхняя граница независимого пути на реальных данных ненаблюдаема (мутант 18:50 даёт те же RV) — её ловит только синтетика

## T3 — prospective/retro раздельно; первая строка на d; «нет выпуска»; незакрытая цель
CHECK: syn::prop_status (мутант status_mix); logic::prop_first_row (last_row), prop_refused (refused_evaluated, refused_kept_for_issued_d), prop_open (open_computed), syn::prop_closed (nobar, bar_1830, nomanifest)
EXPECT: passed; мутанты пойманы
EVIDENCE: logic 15 passed, syn 20 passed

## T4 — расхождения путей и rck; t⁺ изменён
CHECK: logic::prop_bad_indep (no_indep_check), prop_bad_rck (no_rck_check), prop_changed (t_changed_off)
EXPECT: passed; мутанты пойманы
EVIDENCE: passed

## T5 — в сводке нет p и интервалов; число в md — из таблицы
CHECK: syn::prop_no_p (мутант p_line); real::test_write_files_header_and_numbers_from_table; real::test_check_catches_tampering[md_number|csv_value|hdr_sha|journal_prefix]
EXPECT: passed
EVIDENCE: real 12 passed

## T6 — `--show`, `--check` ничего не пишут; `--write` не перезаписывает
CHECK: real::test_show_reads_only_and_shows_retro, test_check_reads_only_ok_and_new_lines_noted, test_second_write_is_noop_and_changed_journal_adds_version; logic::test_do_write_versions_noop_and_never_overwrites, test_write_mutant_is_caught (noop_off)
EXPECT: снимки совпали; повтор — noop; иной результат — новая версия, старые байты те же
EVIDENCE: passed

## T7 — реальный журнал: 8 retro, 0 prospective закрытых, цель 23.11 «не закрыта»
CHECK: real::test_real_journal_8_retro_0_prospective_target_open, test_unclosed_target_is_not_in_table_and_mutant_closes_it
EXPECT: 8 пар retro (t⁺ 11.11…20.11), открыта d 20.11 → 23.11 prospective; мутант closed без проверок закрывает 23.11
EVIDENCE: passed

Дефектов модуля не найдено (xfail нет). Закрыто 7 из 7.

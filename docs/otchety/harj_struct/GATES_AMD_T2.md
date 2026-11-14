# GATES — AMD-T2 (тестировщик): `tests/test_s18_amd_tab.py`, `test_s18_amd_doc.py` (+ `test_s18_amd_tab_mut.py`, `test_s18_amd_doc_mut.py`, `test_s18_amd_runchk.py`, помощник `test_s18_amd_t2h.py`), 14.11.2026

### GT2.1 — тесты проходят на боевом коде
CHECK: `AMD_SLOW=1 python3 -W ignore -m pytest tests/test_s18_amd_tab.py tests/test_s18_amd_doc.py tests/test_s18_amd_tab_mut.py tests/test_s18_amd_doc_mut.py tests/test_s18_amd_runchk.py -q`
EXPECT: passed, 0 failed, код 0
EVIDENCE (после исправления автором `WATCH`, 14.11): `68 passed, 2 skipped` (2 skipped — режим файла-мутанта AMD_MUT_DIR; xfail снят, `test_doc_watch_paths_exist` проходит, мутант «WATCH от H.parents[1]» ловится `test_mut_watch_from_docs_parents_is_caught`); sha256 CHECKPOINT, ALL_TRIALS, reps.parquet, AMD_LADDER.csv, AMD_REPORT.md до и после прогона равны. Без AMD_SLOW: `test_slow_L3_row_equals_saved_bitwise_and_mutants_differ` пропущен. Закрыт.

### GT2.2 — мутации М3, М4, М5, М7, М8, М10, М11, М12 пойманы
CHECK: тесты `test_mut_caught[<мутант>]` — мутант (подмена строки исходника, копия в tmp-дереве) подложен, проверка `chk_*` обязана поднять AssertionError (`pytest.raises`)
EXPECT: каждый мутант пойман; подмена, не нашедшая строки, — ошибка теста
EVIDENCE: см. таблицу; 23 мутанта `amd_tab` + 15 `amd_doc` + сканер реестра (3 вставки) + медленный мутант `MIN_W = 1`. Закрыт (отступление: мутанты — подмены в памяти, а не файлы в AMD_MUT_DIR; режим файла-мутанта поддержан тестами `test_mut_file_from_amd_mut_dir_is_caught`, но на реальных файлах-мутантах не прогонялся).

| № | мутант | упавший тест / проверка |
|---|---|---|
| М3 | L4 на F_fr | `test_s18_amd_tab_mut::test_mut_caught[m3a_L4_na_F_fr]` (`chk_real`: share L4 ≠ 0,137061131983525), `…_synth` (`chk_known`) |
| М3 | repro на Q_fr | `[m3b_repro_na_Qfr]` (`chk_real`: repro ≠ S_AM_SYN.csv) |
| М3 | MIN_W = 1 в L3 (медленно) | `test_s18_amd_runchk::test_slow_L3_row_equals_saved_bitwise_and_mutants_differ` (AMD_SLOW=1: боевая строка = reps.parquet побитно, мутант даёт другую) |
| М4 | знак share (по среднему / по повтору) | `[m4a_znak_share_m]`, `[m4a_…_synth]`, `[m4b_znak_share_po_r]` |
| М5 | `--check` пишет таблицу / отчёт / reps / CHECKPOINT (sha + mtime) | `[m5a…m5d]` (tab), `[m5a…m5c]` (doc) |
| М7 | 1,645 / δ = 0,05 / ddof = 0 / односторонний / непарная разность | `[m7a…m7e]` |
| М8 | ничья — меньший / не L3 / не «память» / не AM | `[m8a…m8d]` |
| М10 | `--write` пишет CHECKPOINT / реестр / отчёт; amd_run пишет в реестр | `[m10a…m10c]` (tab, doc), `test_mut_registry_write_in_write_phase_is_caught_by_scanner` |
| М11 | выброшенная ступень (в т. ч. вместе с проверкой телескопа); ступень двоится | `[m11a…m11c]`, `test_state_and_lam_fix_refusals` |
| М12 | число подменено / «подавляет» ↔ «компенсирует» / число вписано в генератор / ответ не по `main` / первая строка не ответ / check не сверяет отчёт | `test_s18_amd_doc_mut::test_mut_caught[m12a…m12j]` |

### GT2.3 — изоляция процесса (классы № 43/52): общий прогон всех `tests/test_s18_amd_*.py`
Причина (воспроизведена: `runchk + walk + world` → 3 failed): мои фикстуры снимали сторож `amd_guard.uninstall()`, но оставляли `amd_*` в `sys.modules`; `install()` вызывается лишь при первом импорте модуля, а фикстуры AMD-T1 ставят сторож только если модуль уже в их кэше, — поэтому тесты T1 читали `w5g.parquet` без сторожа и без явных колонок. Исправление: `T.cleanup()` в teardown tab/doc/runchk — снять сторож и убрать `amd_*` из `sys.modules` и пакета.
CHECK: `AMD_SLOW=1 python3 -W ignore -m pytest tests/test_s18_amd_*.py -q` (прямой и обратный порядок файлов)
EVIDENCE: прямой — `106 passed, 2 skipped`; обратный — `106 passed, 2 skipped`. Закрыт.

### GT2.4 — формат после независимой проверки (знак D-tie «плюс — подавляет», `joint_L1_L3`, первая строка с оговорками, доля с «(при вердикте …)»)
Тесты обновлены без ослабления: `chk_report` сверяет столбец «доля» с оговоркой по вердикту, знак и число D-tie, вердикт и пометку «диагностика» у `joint_L1_L3`; `chk_known` — известные ответы `dtie` (share(D-tie) − share(L3)) и `joint_L1_L3` (L1 − L3) и пометку в таблице. Новые мутанты пойманы: `tab_mut[m13a_znak_dtie_obratno]`, `[m13b_joint_bez_pometki_diagnostika]`, `[m13c_joint_ne_L1_L3]`; `doc_mut[m14a_znak_dtie_obratno_v_tekste]`, `[m14b_joint_bez_pometki_diagnostika]`; `[m12i_perva_stroka_ne_otvet]` перенацелен на новую строку источника.
CHECK: `AMD_SLOW=1 python3 -W ignore -m pytest tests/test_s18_amd_*.py -q` (прямой и обратный порядок)
EVIDENCE: прямой — `111 passed, 2 skipped`; обратный — `111 passed, 2 skipped`. Закрыт.

## Найденное
- Дефект `amd_doc.py` (строка 21): `WATCH` строится от `H.parents[1]` (= `docs/`), пути на reps.parquet, CHECKPOINT, ALL_TRIALS — несуществующие `docs/data/…`, `docs/docs/…`; `--check` отчёта следит только за таблицей и отчётом. Исправлено автором 14.11 (корень путей + отказ `--check` на несуществующий путь); тест `test_doc_watch_paths_exist` без xfail, мутант ловится.
- Код автора не правился. Реальные боевые `--check` (tab, doc, run): `--check: ok`.

## Реестр
закрыто 4 из 4; ABANDON: 0; pending: 0

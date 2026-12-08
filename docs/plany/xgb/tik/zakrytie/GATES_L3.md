# GATES — лист ЗК-Л3 (описание 2.2 и приложение), 08.12.2026

Файл написан до первой правки кода; EVIDENCE заполняется по ходу. Статус: разработка; данные после 27.02.2026 не читались; новых пар не открывается. До работы: `POPYTKI.csv` sha256 `7356b920ef31b5f2…` (1876 попыток), `PROSMOTRY.csv` `0b2f06348269244e…`, `VYBOR_K11.csv` `56288b99f351f2c8…`; свёртка sha256 файлов листов Л1, Л2 (st42_*, st43_*, их тесты, `zakrytie/*` до этого файла) `5c3c085118e1546f…`; до работы `st41_manifest --check` — 21919 файлов, `st42_run --check` — 6 из 6, `st43_ryady --check` — ok.

## G1 — опора в описании названа «логарифмическая HAR по панели 17 бумаг»; K14 — только HAR-J
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st44_opisanie.py
EXPECT: зелёные; название опоры стоит в заголовке раздела 2, в «двух словах», в разделах 5 и 6; ни одно упоминание K14 не называет опору K14 (мутант «опора названа K14» пойман)
EVIDENCE: «10 passed» (`test_opora_is_named_in_heading_summary_and_results`, `test_k14_never_names_the_opora_description_and_known_phrases`, мутанты `test_mutant_opora_called_k14_is_caught`: 6 фраз + замена заголовка); до правки заголовок и фраза были «HAR-опора»

## G2 — оговорки У12, У14, У1 заменены фактом решения владельца 08.12.2026 (X-032); У13 — «оставлено как есть»; остальные оговорки на месте
CHECK: тот же файл тестов и tests/test_gl3v_xgbtik_st40_sostav.py
EXPECT: слов «решения исполнителя по умолчанию» и «вынесенные ему» в тексте нет; есть «08.12.2026», «X-032», «У13»; все 11 оговорок раздела 6 на месте (число пунктов раздела 6 не меньше прежнего)
EVIDENCE: `test_owner_decision_replaces_executor_defaults`, `test_all_eleven_caveats_kept` (11 из 11 по заголовкам, как в коммите `a1d456c8f`); `st40_sostav` — зелёные (47 passed st40)

## G3 — запрет по выходным описан точно по `zakrytie/VYHODNYE.csv`
CHECK: тот же файл тестов
EXPECT: в тексте 72 даты, 1201 строка на горизонт, по годам 2018 — 3 / 51, 2021 — 1 / 17, 2024 — 3 / 51, 2025 — 65 / 1082; даты 2018, 2021, 2024 перечислены; оговорка про 01.11.2025; числа сверены с csv независимо
EVIDENCE: `test_weekend_dates_exactly_as_independent_count_from_series` — независимый счёт по `ryady_x026/XGB_X026_h1.parquet`: 72 даты, 1201 строка, 5383 строки 2025 года; в тексте 7 дат до 2025, «с 01.03.2025 по 28.12.2025», 33 субботы и 32 воскресенья, 01.11.2025; `test_weekend_csv_matches_cell_meta_or_build_fails` (мутант)

## G4 — таблица «K14, опора без деревьев, версия» и строки сравнения в результатах описания; числа = csv
CHECK: тот же файл тестов
EXPECT: в разделе 5 подразделы с таблицей трёх строк (h 1, 5, 22: M17 full А, full Б, без 2022, 2019, dev, шаги, p) и тремя строками сравнения; каждое число из csv стоит в тексте; мутант «число правлено руками» пойман
EVIDENCE: `test_tri_table_numbers_equal_csv_and_vklad` (`st44_check.numbers_tri` по подразделам 5.7–5.8 — пусто; не вхолостую: на пустом тексте > 60 пропусков; М17 = `VKLAD.csv` до 5e-7), `test_tri_and_stroki_are_in_results_section` («взято 5 из 8» и «7 из 8»), `test_mutant_hand_typed_number_in_tri_or_stroki_is_caught` (3 правки в 5.7–5.8)

## G5 — `st40_run --write` / `--check`; таблицы не шире 60 знаков
CHECK: OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.st40_run --check
EXPECT: «N из N файлов совпали побитно», код 0
EVIDENCE: `st40_run --check` — «3 из 3 файлов совпали побитно» (код 0); таблицы не шире 60 (`test_wide_tables_are_not_wider_than_60`, сборка отказывает до записи)

## G6 — `PRILOZHENIE.md` из csv-источников: десять частей, шапка со статусом и sha256 источников; `st44_run --write` / `--check`
CHECK: OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.st44_run --check; pytest tests/test_gl3v_xgbtik_st44_*.py
EXPECT: файлы совпали побитно; тест «приложение содержит все десять частей»; мутант «число в тексте расходится с csv» пойман
EVIDENCE: `st44_run --check` — «4 из 4 файлов совпали побитно»; `test_prilozhenie_has_all_ten_parts_in_order`, `test_numbers_of_the_appendix_equal_sources` (253 проверки на пустом тексте — не вхолостую), `test_mutant_number_in_text_differs_from_csv_is_caught` (4 мутанта), `test_mutant_source_csv_changed_builder_follows_and_old_check_catches`; 16 passed

## G7 — счёт попыток по кругам 1–11 из `POPYTKI.csv`: сумма 1876; сноска про строки с номером 12 в `PROSMOTRY.csv`
CHECK: тесты st44
EXPECT: 11 строк, нарастающий итог заканчивается 1876, круга 12 нет; сноска названа; мутант «попытка лишняя / пропущена» пойман
EVIDENCE: `test_attempts_by_rounds_sum_to_1876_and_round_12_is_not_there` (165, 211, 16, 34, 34, 66, 244, 88, 105, 209, 704 → 1876; сноска «круга 12 в нём нет», 6 строк), `test_mutant_extra_or_missing_attempt_breaks_the_gate` (1875 / круг 12 / пропуск номера — отказ), `test_prosmotry_round_12_rows_are_the_dec_2025_record`

## G8 — список умолчаний У1–У14 со статусом после X-032: `UMOLCHANIYA_U1_U14.md`
CHECK: тесты st44
EXPECT: 14 записей; У1, У12, У14 — «принято владельцем»; У13 — «оставлено как есть»; У2–У11 — «техническое»; тексты — дословно из `krug_11/UMOLCHANIYA.md` и журнала (У14); запись журнала указана
EVIDENCE: `test_defaults_u1_u14_status_after_x032_and_verbatim_texts` (У1–У7 — X-026, У8–У11 — X-027, У12 — X-028, У13 — X-029, У14 — X-030; строки журнала содержат номер), `test_mutant_status_follows_owner_text_not_a_constant`, `test_missing_u14_in_journal_is_an_error`

## G9 — манифест включает `ryady_x032/` и снова сходится
CHECK: python3 -m models_v2.gl3v.xgbtik.st41_manifest --write; затем --check; pytest tests/test_gl3v_xgbtik_st41_manifest.py
EXPECT: «совпали N файлов», N = 21919 + число файлов `ryady_x032/` (49); тесты манифеста зелёные
EVIDENCE: «записано 21968 файлов, 335407455 байт»; `--check` — «совпали 21968 файлов»; `tests/test_gl3v_xgbtik_st41_*.py` — 15 passed; в манифесте 49 строк `ryady_x032/`

## G10 — тесты st40_*: правлены только ожидания, закрепляющие заменяемые слова; каждая правка в журнале «было → стало → почему равносильно»
CHECK: git diff tests/test_gl3v_xgbtik_st40_*.py; ZHURNAL_L3.md
EXPECT: правки только строк с «HAR-опора» (заголовок раздела 2); проверки чисел не тронуты; число тестов st40 не уменьшилось
EVIDENCE: изменены три строки в `test_gl3v_xgbtik_st40_sostav.py` (2) и `…_ssylki.py` (1) — только строка заголовка раздела 2; 47 passed до и после; «было → стало → почему равносильно» — `ZHURNAL_L3.md`, раздел «Правки тестов st40_*»

## G11 — запреты: `POPYTKI.csv`, `PROSMOTRY.csv`, `VYBOR_K11.csv` не менялись; файлы Л1, Л2 не менялись
CHECK: shasum -a 256 тех файлов; свёртка файлов Л1, Л2
EXPECT: хэши равны записанным выше
EVIDENCE: `POPYTKI.csv` 7356b920ef31b5f2…, `PROSMOTRY.csv` 0b2f06348269244e…, `VYBOR_K11.csv` 56288b99f351f2c8… — после работы те же; свёртка файлов Л1, Л2 — `5c3c085118e1546f63a33829a9960f40dd4521c410cd522ede6f1b7d69548406`, та же; `st42_run --check` — 6 из 6; `st43_ryady --check` — ok

## G12 — полный прогон тестов пакета
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings $(ls tests/test_gl3v_xgbtik_*.py) > файл
EXPECT: красных нет (до работы: 1872 по журналу Л1 + тесты Л2)
EVIDENCE: «1917 passed in 440.01s» (1891 до работы по журналам Л1 и Л2 + 26 новых st44); красных 0; вывод — `scratchpad/full.txt` (временный, не в репозитории); после этого менялась только строка-константа справки `WHAT[1]` в `st44_popytki.py` — `st44_run --write`, затем 88 passed (st40, st41, st44)

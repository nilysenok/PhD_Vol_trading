# GATES — В14-H5R5: h5, круг 5 — уровень рынка входом модели (обучения), kodir, 05.12.2026 (записан до первого обучения, около 03:46 MSK по `date`, после регистрации 03:44:54; EVIDENCE — 04:03–04:05)

Все команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; `R=/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`; пакет `python3 -W ignore -m models_v2.gl3v.lgbm_h5b --data-root $R <режим>`. Режим «--gate» не запускается. Потоков LightGBM 2.

## G0 — карточки и PORYADOK зарегистрированы (sha256, время) до первого обучения; файлы после регистрации не менялись
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5b --data-root $R --check-order
EXPECT: «order: OK», rc 0 (sha карточек H5-18, H5-19 и PORYADOK = REGISTR.md; время регистрации раньше mtime любого файла обучения в data/regen/gl3v_lgbm/h5b)
EVIDENCE: «order: OK», rc 0. Регистрация 03:44:54; первый файл обучения (B0, воспроизведение) 03:48:08, первый файл кандидата (H5-18) 03:53:27.

## G1 — только t⁺ ≤ 31.12.2021: отказ в коде на строке t⁺ 2022-01-03 (панель и обучение); max t⁺ в парах ≤ 2021-12-31
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5b --data-root $R --check-guard
EXPECT: «guard: OK», rc 0
EVIDENCE: «guard: max t⁺ в парах 2021-12-30, max дата 2021-12-23; guard: OK», rc 0. Тест `test_guard_refuses_t_plus_after_2021_and_filter_at_read` — отказ и фильтр при чтении.

## G2 — воспроизведение GF175 своим обучением: max |Δ ln f| ≤ 1e-9 к сохранённым dev-рядам, М17 dev 0,3693627562 ± 5e-7, H5-7 0,361472 ± 5e-7 (первая строка вывода)
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5b --data-root $R --known
EXPECT: «known: DONE», rc 0
EVIDENCE: зёрна 42, 43, 44: строк 21 386, max |Δ ln f| = 0,0; М17 dev GF175 0,3693627562 (ref 0,3693627562), H5-7 0,361472 (ref 0,361472); «known: DONE», rc 0. (В сохранённых рядах 21 471 строка: лишние 85 — последние 5 дат с целью в 2022, в dev-пары не входят.)

## G3 — PIT входов рынка: порча RV после X ×1000 не меняет входы строк ≤ X; мутанты «вход рынка с датой d+1» и «окно m252 +1 день» ловятся; нулевой набор столбцов даёт матрицу GF175 побитно
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h5b.py -q -k "pit or mutant or nest"
EXPECT: passed, 0 failed
EVIDENCE: 4 passed (вместе с остальными тестами файла: 13 passed in 2.7 s), rc 0.

## G4 — судья (условия (i)–(vii)) воспроизводит известные числа круга 2 для GF175 → H5-7: +2,14 %, годы +3,12/+2,01/+4,40/+2,02/−1,80, 11 бумаг, p DM 0,0068, зёрна +2,16/+2,15/+2,09, без хвоста +1,42, без MTLR +1,46 (допуск 0,005 п. п.)
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5b --data-root $R --check-judge
EXPECT: «judge: OK», rc 0
EVIDENCE: «эффект 2,136 %, лет 4, бумаг 11, p DM 0,0068, без хвоста 1,42, без MTLR 1,46; расхождения: нет; judge: OK», rc 0.

## G5 — все обучения готовы: 63 модели dev (B0, H5-18, H5-18.S, H5-18.C, H5-19, H5-19.S, H5-19.C по 9), ключи Д5 текущие
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5b --data-root $R --status
EXPECT: 63 из 63, устаревших 0, rc 0
EVIDENCE: «всего 63 из 63, устаревших 0», rc 0; все семь конфигураций 9/9.

## G6 — вердикт по (i)–(vii) для H5-18 и H5-19 посчитан, таблицы записаны, пересборка `--check` совпадает
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5b --data-root $R --judge && python3 -W ignore -m models_v2.gl3v.lgbm_h5b --data-root $R --check
EXPECT: «check: OK», rc 0
EVIDENCE: H5-18 −1,445 % — отказ (i)–(vii); H5-19 −9,584 % — отказ (i)–(vii); «check: OK», rc 0 (таблицы `tablitsy/*.csv`).

## G7 — тест 2019 замороженного протокола: код протокола на своём ряде GF175 даёт 0,404545 и H5-7 0,386889 (допуск 5e-7); сырой f своих моделей якорей 2017 и 2019 равен ряду t19 GF175 (max |Δ ln f| ≤ 1e-9); у непринятых ступеней тест не считается (отказ в коде)
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5b --data-root $R --check-t19
EXPECT: «t19: OK», rc 0
EVIDENCE: «GF175 0,404545 (ref 0,404545), H5-7 0,386889 (ref 0,386889), max |Δ ln f| к t19 0; t19: OK», rc 0. `--t19 H5-18` → «отказ: H5-18 не принята … не считается», rc 1 (ожидаемо).

## G8 — читались только разрешённые файлы (без `_add_`, full, vorota, itog, srav, proverka/F14, fwd, OTL, PROTOKOL_OTLOZH, .env); даты чтения ≤ 2021-12-31
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5b --data-root $R --check-reads
EXPECT: «reads: OK», rc 0
EVIDENCE: «reads: чтений 3; OK», rc 0 (features_all, features_pit_v3 с фильтром date ≤ 2021-12-31 и панель `lgbm_h5a`). Оговорка: сохранённые ряды `_dev_` и t19 читаются в `--known` / `--check-t19` (в журнал этой проверки не входят); `fstage.final_spec` (код закрытых этапов) читает dev-таблицы выбора HP — не логируются.

## G9 — тесты пакета (синтетика + мутанты) зелёные целиком; файлы кода ≤ 500 строк; чужие пакеты и тесты не изменены
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h5b.py -q; wc -l models_v2/gl3v/lgbm_h5b/*.py | sort -n | tail -3; git status --short -- models_v2 tests docs/plany/lgbm/VOROTA.csv
EXPECT: passed, 0 failed; максимум ≤ 500; в git status только `?? models_v2/gl3v/lgbm_h5b/`, `?? tests/test_gl3v_lgbm_h5b.py`
EVIDENCE: 13 passed; максимум 152 строки (train.py); `?? models_v2/gl3v/lgbm_h5b/`, `?? tests/test_gl3v_lgbm_h5b.py` — мои; ` M models_v2/gl3v/lgbm_itog/*`, ` M models_v2/gl3v/lgbm_srav/*`, ` M tests/test_gl3v_lgbm_itog*.py` — правки других листов в той же копии, не мои, не трогал.

## Реестр
закрыто 10 из 10; ABANDON: 0; pending: 0

# GATES_R — расчётчик лестницы XG5 (XGBoost h = 5, критерий В2), 03.12.2026

Основа: `.claude/rules/polnota.md`, шаблон `templates/GATES.md`. Корень CHECK — `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lest`; перед командами `export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONWARNINGS=ignore`.
Оговорка: файл гейтов составлен по требованиям раздела Р задания после расчёта (не до него — отступление от `polnota.md` п. 1); EVIDENCE — фактический вывод запуска 03.12.2026 в конце работы.

## G1 — контроль воспроизведения: М17 опор и I5·К1 из рядов равны записанным до 1e-6; ряд K2 (наш код) и ряд I4 (`gbm.xgb_series`) равны сохранённым до 1e-9
CHECK: grep -E '"ok"|maxdiff' docs/plany/lestnicy/XG5/rezultat/CONTROL.json
EXPECT: "ok": true; обе разности рядов 0.0 (≤ 1e-9)
EVIDENCE: "I4_series_maxdiff": 0.0, "K2_series_maxdiff": 0.0, "ok": true (rc 0). М17: I5·К1 dev 0,37911813401425454 против записанного 0,3791181340142546; full 0,6230091032395748 против 0,6230091032395748; K2 dev 0,3789272093608799 против 0,37892720936088; full 0,6258414235238341 против 0,6258414235238341.

## G2 — регистрация раньше рядов: последняя строка `reg` LAD.XG5 раньше первого файла ряда
CHECK: awk -F, '$1=="reg" && $2 ~ /^LAD\.XG5/ {print $9}' docs/otchety/gl3v/REESTR.csv | sort | tail -1; stat -f %Sm -t %Y-%m-%dT%H:%M:%S data/regen/gl3v/LEST/XG5/*.parquet | sort | head -1
EXPECT: первое время меньше второго
EVIDENCE: 2026-12-03T23:06:30 < 2026-12-03T23:06:35 (rc 0). Кроме того `series.need_registered` отказывает без регистрации и при изменении sha кода или карточки после неё (тест `test_compute_requires_registration_refuses_overwrite_and_checks_determinism`).

## G3 — в реестре 14 строк `reg` и 14 строк `res` с префиксом LAD.XG5; пары (id, h = 5) уникальны
CHECK: grep -c '^reg,LAD.XG5' docs/otchety/gl3v/REESTR.csv; grep -c '^res,LAD.XG5' docs/otchety/gl3v/REESTR.csv
EXPECT: 14 и 14
EVIDENCE: 14 и 14 (rc 0); строк LAD.XG5 до регистрации — 0 (`REG_BEFORE.json`)

## G4 — тесты пакета: итог числом
CHECK: python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_lest_xg5_*.py
EXPECT: все passed, 0 failed
EVIDENCE: 46 passed in 3.46s (rc 0)

## G5 — мутанты ловятся: «закрыто + 1» (путь обучения и проба PIT), «ворота по dev вместо full», «порог В2 сдвинут» (в таблице решения и в счёте бумаг), выбор по минимуму full (№ 213), контроль допущен, К0 с калибровкой, ключ порядка, подмена числа в выходах, 2026
CHECK: python3 -m pytest -q -p no:cacheprovider -k "mutation or caught" tests/test_gl3v_lest_xg5_*.py
EXPECT: все выбранные passed (каждый тест сам утверждает, что мутант отличается от честного пути)
EVIDENCE: 11 passed, 35 deselected in 1.86s (rc 0). Соответствие: «закрыто + 1» — `test_mutation_closed_plus_one_caught_in_fit_path` и `test_pit_probe_sensitive_to_closed_plus_one`; «ворота по dev» — `test_mutation_gate_by_dev_caught`; «порог сдвинут» — `test_mutation_threshold_shifted_caught`, `test_mutation_threshold_in_measures_caught`; выбор по min full — `test_mutation_min_full_selection_caught`; контроль допущен — `test_mutation_controls_admitted_caught`; К0 с КЛ — `test_mutation_k0_gets_calibration_caught`; подмена числа — `test_mutation_substituted_number_and_sign_caught`; ключ порядка — `test_mutation_key_changes_order_and_is_caught`.

## G6 — `--check` (только чтение): ряды = ROWS.json; выходы = сборке из ROWS.json; sha кода и карточки не изменились
CHECK: python3 -m models_v2.gl3v.lest_xg5.run --check
EXPECT: check: ok (rc 0); файлы не меняются (тест `test_check_reads_only`)
EVIDENCE: check: ok (rc 0)

## G7 — выборка 2026 и закрытые области не открываются: нет обращений в исходниках пакета; годы теста ≤ 2025 проверяются в коде и тестом
CHECK: grep -rn "data/fwd\|OTL\|test_locked\|\.env" models_v2/gl3v/lest_xg5/*.py | wc -l; python3 -m pytest -q -p no:cacheprovider -k "2026 or closed_areas" tests/test_gl3v_lest_xg5_*.py
EXPECT: 0; passed
EVIDENCE: 0; 3 passed (`test_years_guard_refuses_2026_and_before_2017`, `test_no_closed_areas_in_package_source`, `test_no_2026_in_series`)

## G8 — запись только в своё владение: из общих файлов изменён лишь реестр `docs/otchety/gl3v/REESTR.csv` (через `common/reestr.py`)
CHECK: git status --short -- docs/otchety/gl3v
EXPECT: только ` M docs/otchety/gl3v/REESTR.csv`
EVIDENCE: ` M docs/otchety/gl3v/REESTR.csv` (rc 0)

## G9 — выбранная ступень по В2 названа первой строкой REZULTAT.md; В1 и В3 помечены «справочно, на выбор не влияют»
CHECK: head -1 docs/plany/lestnicy/XG5/rezultat/REZULTAT.md; cut -d, -f1,2 docs/plany/lestnicy/XG5/rezultat/RESHENIE.csv
EXPECT: первая строка «Выбрано по В2: …»; три строки критериев со статусами
EVIDENCE: «Выбрано по В2: LAD.XG5.XL6.К1 — М17 full 0,6228 (М17 dev 0,3793, запас к цели 33,0 %; цель 0,930, ворота ≤ 0,9021)»; B2 «выбор (действует)», B1 и B3 «справочно, на выбор не влияют»

## G10 — размер файлов кода ≤ 500 строк, тесты не пишут в боевой реестр (№ 226 а)
CHECK: wc -l models_v2/gl3v/lest_xg5/*.py | sort -n | tail -2; python3 -m pytest -q -p no:cacheprovider -k "battle_registry or file_sizes" tests/test_gl3v_lest_xg5_*.py
EXPECT: максимум ≤ 500; passed
EVIDENCE: 156 (run.py) и итог 745; 2 passed

## G11 — зёрна и число обучений как в карточке: dev 36 обучений (XL1–XL4 по 3, XL5 9, XL6 15)
CHECK: grep -E "обучений" docs/plany/lestnicy/XG5/rezultat/REZULTAT.md
EXPECT: dev 36
EVIDENCE: «обучений: dev 36, full-добавка 30» (в full-добавку входит пересчёт якоря 2021 для сверки детерминизма с рядом dev: XL3 3, XL4 3, XL5 9, XL6 15)

## Реестр
закрыто 11 из 11; ABANDON: 0; pending: 0

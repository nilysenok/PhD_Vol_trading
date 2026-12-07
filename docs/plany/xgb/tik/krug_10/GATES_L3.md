# GATES — лист К10-Л3: стражи реестра, открытие круга 9, обёртка под круг 10 (st30_*, st33_*); агент kodir, 07.12.2026

Основа: `zadaniya/KRUG_10.md` (лист К10-Л3), `zadaniya/KRUG_8.md` («Общее»), карточки `krug_9/KARTOCHKA_K9.md` (п. 4–5), `krug_10/KARTOCHKA_K10.md` (п. 3–4, 4.8), `.claude/rules/polnota.md`.
Запуск: `cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb && OMP_NUM_THREADS=1 python3 …`. Данные позже 27.02.2026 не читаются. Открытие круга 9 — один раз, после зелёных G1–G9 и `--suho`. Круг 10 не открывается.
Причина красных стражей (названа до правки): боевой `POPYTKI.csv` после открытия круга 8 содержит 8 ступеней T25* / T12_25* (88 пар); `st22_stages.register_all` и `sravn_data.register_all` регистрируют только st15–st21: пакеты `st27_stages`, `st29_stages` в таблице пакетов обёртки отсутствуют.

## G1 — три стража реестра зелёные, тесты не менялись
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_sravn_reestr.py tests/test_gl3v_xgbtik_st14_reestr.py tests/test_gl3v_xgbtik_st22_reestr.py; git diff --stat -- tests/test_gl3v_xgbtik_sravn_reestr.py tests/test_gl3v_xgbtik_st14_reestr.py tests/test_gl3v_xgbtik_st22_reestr.py
EXPECT: 18 passed; diff пуст
EVIDENCE: до правки «3 failed, 15 passed»; после «18 passed in 29.34s»; git diff по трём файлам — 0 строк

## G2 — регистрация пакетов: тест красный до правки (мутант «пакеты кругов 8–9 не подключены»), зелёный после; формы G0 круга 9 знает `sravn_data.register_all` (и при повторном вызове); число форм после `st22_stages.register_all` прежнее (11); `st32` регистрируется, реестр ST29 возвращается
CHECK: pytest -q tests/test_gl3v_xgbtik_st33_registraciya.py
EXPECT: passed
EVIDENCE: до правки «6 failed» (вывод хука); после «7 passed in 1.42s»; в полном прогоне после исправления теста (устойчив к загрязнению реестра другими тестами) — зелёный

## G3 — команды прежних кругов: `st22_otchet --svodka --check`, `sravn_run --check`, `tabl_run --check` — исход тот же, что до правки
CHECK: три команды до и после правки (вывод — в журнале)
EXPECT: тот же исход
EVIDENCE: до и после совпали: sravn_run — «сверка: расходятся [SRAVNENIE.csv, PO_BUMAGAM.csv, PO_GODAM.csv, PROVERKA_VHODOV.csv, T2019_OTDELNYJ.csv, T2019_OTDELNYJ_PO_BUMAGAM.csv, SRAVNENIE.md]» (версия h22 X-025, те же причины, что у красных `sravn_k7_version`); tabl_run — ValueError «OPORA_VERSIYA_HARJ.csv: версия h22 не совпала» (остаток X-025); svodka — «расхождение: OTCHET_TIK.md» и отказ «прогноз формы не готов у T12_25k12 · T2v …» (круг 8 пересобирается по правилу круга 7 — не его файл). Боевые файлы прежних кругов не пересобирались. Стражи реестра при этом зелёные

## G4 — пакет круга 9 в обёртке (st29 без API30): готовность по ключу, формы G0 / FORMS11, кадры; пакет круга 10 подключается только для круга ≥ 10 и не загрязняет пакет круга 9
CHECK: pytest -q tests/test_gl3v_xgbtik_st30_st29.py
EXPECT: passed
EVIDENCE: 6 passed (в составе 30 passed файлов К10-Л3); мутант «готовность без проверки ключа» пойман

## G5 — файл кандидатов круга 9 по карточке (роли, горизонты), CELI_K9 = TSELI (проверяет код), отчёт: «рядом» — опоры k, g, m без деревьев и опора + 0,25 (круг 8 остаётся побайтно прежним)
CHECK: pytest -q tests/test_gl3v_xgbtik_st30_k9.py; st30_run --kandidaty-k9-check; st30_run --check --krug 8
EXPECT: passed; «KANDIDATY.csv совпал»; «сверка: 3 файла совпали»
EVIDENCE: 4 passed; «KANDIDATY.csv совпал; строк 41»; «сверка: 3 файла совпали» (круг 8, после всех правок отчёта)

## G6 — блоки отчёта: «попытки нарастающим итогом» и «умолчания, принятые без владельца» (из `krug_N/UMOLCHANIYA.md`; нет файла — блока нет; таблица шире 60 знаков в файле — отказ до записи)
CHECK: pytest -q tests/test_gl3v_xgbtik_st30_umolchaniya.py
EXPECT: passed
EVIDENCE: 4 passed; мутант «блок не читается из файла» пойман

## G7 — правило круга 10 параметром (опора o*): одна опора на три горизонта, h5 / h22 — v100, h1 — лучшая из 12 и v100 с ничьей 0,1 % в пользу v100; `st` и справки не выбираются; мутанты пойманы; разбор файла `OPORY_K10_dev.csv`; кандидаты круга 9 и 10 — известный ответ
CHECK: pytest -q tests/test_gl3v_xgbtik_st30_k10.py
EXPECT: passed
EVIDENCE: 9 passed; мутанты: «выбор попал на st», «опора на h1 не та, что на h5 / h22», «ничья решена в пользу 12» — каждый пойман; `st30_run --kandidaty-k10-check` — «KANDIDATY.csv совпал; строк 55» (опора lp62k из `OPORY_K10_dev.csv`)

## G8 — тесты st30 зелёные (45 прежних + новые)
CHECK: pytest -q tests/test_gl3v_xgbtik_st30_*.py
EXPECT: passed
EVIDENCE: 68 passed in 16.74s

## G9 — `--suho --krug 9` на боевых ячейках: ошибок нет; только dev
CHECK: python3 -m models_v2.gl3v.xgbtik.st30_run --suho --krug 9
EXPECT: «сухая проверка: ошибок нет; ступеней 15, пар (ступень, форма) 105»
EVIDENCE: «K14 h1: полное окно (А) 0.4825; K14 h5: … 0.7296; K14 h22: … 0.9014 / сухая проверка: ошибок нет; ступеней 15, пар (ступень, форма) 105»; dev совпал с `krug_9/OCENKA_dev_L2.csv` (T12_26gqv100 h1 0,2915; T12_26kqu25… T26kqu25 h5 0,3821)

## G10 — открытие круга 9 (один раз): sha256 и число строк POPYTKI.csv и PROSMOTRY.csv до; после — число добавленных строк
CHECK: sha256sum + wc -l до и после; st30_run --otkryt --krug 9 --da "…"
EXPECT: попыток добавлено 105 (№ 859–963), просмотров 0
EVIDENCE: до `abeb36b2cf9b6521…6db0ef`, 859 строк (858 попыток) / `400a759df104288261bf1b282c1686c54757c26ad7d8941d82c362544f7ab80b`, 6928; «попыток добавлено 105 (№ 859–963), повторных просмотров 0»; после `7520f4cdb7b30f0e…1a1510`, 964 строки / PROSMOTRY без изменений. Затем `--peresobrat --krug 9` (исправление строки «деревья бумаги» на h1): попыток 0, просмотров +105 (7033 строки, `a5fca44a172f39f1…2576db`)

## G11 — отчёт круга 9: `--check --krug 9` совпал; таблицы не шире 60 знаков
CHECK: st30_run --check --krug 9; подсчёт строк таблиц длиннее 60 знаков в krug_9/OTCHET_KRUG_9.md
EXPECT: «сверка: 3 файла совпали»; 0
EVIDENCE: «сверка: 3 файла совпали»; длинных строк таблиц 0, максимум 52 знака

## G12 — полный прогон тестов пакета: красные — только 5 прежних (X-025)
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings $(ls tests/test_gl3v_xgbtik_*.py) > krug_10/pytest_L3.txt
EXPECT: красные: sravn_k7_version ×3, tabl_k7_real, tabl_real
EVIDENCE: «5 failed, 1561 passed in 692.35s»; красные ровно эти пять (`krug_10/pytest_L3.txt`). Тесты листа К10-Л2 (`st32_*`) в этом прогоне зелёные. Первый полный прогон дал 7 красных: два теста моего листа зависели от «пустого» реестра ST29 (другие тесты сессии оставляют в нём ступени круга 10); тесты исправлены (сравнение с состоянием на входе), повторный прогон — 5

## G13 — команды для круга 10 и инструкция регистрации `st32_*` — в журнале
CHECK: grep -c "st32" krug_10/ZHURNAL_L3.md
EXPECT: ≥ 2
EVIDENCE: 4; `st32_stages` уже подключён (EXTRA_PACKAGES) — ничего править не нужно

## Реестр
закрыто 13 из 13; ABANDON: 0; pending: 0.

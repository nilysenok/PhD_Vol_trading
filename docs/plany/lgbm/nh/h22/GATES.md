# GATES — В26-H22, kodir, 07.12.2026 (запись 16:51 по `date`, до первого обучения; EVIDENCE заполнены 17:31)

## G1 — карточка и гейты записаны раньше первого ряда
CHECK: python3 -m models_v2.gl3v.lgbm_nh22 --order
EXPECT: карточка и GATES старше любого файла в data/regen/gl3v_lgbm/nh/h22/ — «order: OK»
EVIDENCE: «order: OK» (rc 0) на старте обучений 16:51 и после всех обучений 17:31. Карточка записана 16:50, GATES 16:51, первый ряд — после.

## G2 — известный ответ F3: код без опоры воспроизводит NOES s42–44 (шаги 2017–2021)
CHECK: python3 -m models_v2.gl3v.lgbm_nh22 --known
EXPECT: max |Δ ln F| по трём зёрнам ≤ 1e-12 (фактический допуск записан)
EVIDENCE: KNOWN.txt: F3 s42 / s43 / s44 — max |Δ ln F| = 0.0, побитно True. Фактический допуск 0 (движок детерминирован: один поток, зёрна заданы).

## G3 — известный ответ MON: обучением воспроизведены T3c11.M22 s42–44
CHECK: тот же `--known`
EXPECT: max |Δ ln F| ≤ 1e-12 или записан фактический допуск и причина
EVIDENCE: KNOWN.txt: MON s42 / s43 / s44 — max |Δ ln F| = 0.0, побитно True (сохранённые ряды MON воспроизведены именно обучением, не чтением).

## G4 — известный ответ слоёв: ряды ENS.K и ENSK1.K на воспроизведённых членах равны сохранённым dev-рядам
CHECK: тот же `--known`
EXPECT: max |Δ ln F| ≤ 1e-12 для обоих рядов
EVIDENCE: KNOWN.txt: H22-11.ENS.K и H22-18.ENSK1.K — max |Δ ln F| = 0.0, побитно True; «known: DONE», rc 0.

## G5 — три вида на полном наборе строк: 90 обучений, обе версии
CHECK: python3 -m models_v2.gl3v.lgbm_nh22 --status
EXPECT: P, O, PO по 30 из 30 обучений
EVIDENCE: «P: 30 из 30 / O: 30 из 30 / PO: 30 из 30» (rc 0). Плюс 30 обучений вида base (известный ответ).

## G6 — PIT опоры и заглядывание: тесты и мутанты
CHECK: python3 -m pytest tests/test_gl3v_lgbm_nh22.py -q
EXPECT: все passed; мутанты (внутривыборочная опора обучения, строка без опоры в обучении O, опора сдвинута на строку) ловятся
EVIDENCE: «32 passed». Мутанты: test_mutant_in_sample_support_is_caught, test_mutant_row_without_support_in_O_training_is_caught, test_mutant_support_shifted_by_one_row_is_caught; плюс предел дат, дубли, нет строки, отравление цели строк без опоры.

## G7 — разброс: 4 возмущённых набора на вид (120 обучений на вид)
CHECK: python3 -m models_v2.gl3v.lgbm_nh22 --status-bag
EXPECT: P, O, PO по 120 из 120 (или записано, что досчитано)
EVIDENCE: «P: 120 из 120 / O: 120 из 120 / PO: 120 из 120» (rc 0). RAZBROS.csv записан.

## G8 — таблицы VIDY.csv / .md и RAZBROS.csv без выбора вида
CHECK: python3 -m models_v2.gl3v.lgbm_nh22 --tables; ls docs/plany/lgbm/nh/h22/
EXPECT: VIDY.csv, VIDY.md (≤ 60 знаков), RAZBROS.csv; выбора вида нет
EVIDENCE: все три файла есть; строки VIDY.md ≤ 60 знаков; слово «выбран» встречается один раз — в фразе «Вид не выбран»; выбора вида в таблице нет.

## G9 — команды `--full --vid X` и `--t19 --vid X` написаны, проверены на синтетике, на данных не запускались
CHECK: python3 -m pytest tests/test_gl3v_lgbm_nh22.py -q -k "vorota or gate or full or t19 or limit"; ls data/regen/gl3v_lgbm/nh/h22/ | grep -c GATE_STARTED
EXPECT: тесты passed; замков 0 (ворота не открывались)
EVIDENCE: «10 passed, 22 deselected»; замков 0. Отказ без строки разрешения (rc 3, данные не читались), один раз с разрешением, повтор отказ, сбой после замка оставляет замок.
Оговорка: расчётные функции `runners.run_full` / `run_t19` проверены на синтетике по частям (`train_members`, `add_mon`, `rows_of`, `limit_dates`) и разбором сигнатур по коду; целиком на настоящих данных не прогонялись (запрещено заданием).

## G10 — охрана замыканий ворот и существующие пакеты не тронуты
CHECK: python3 -m pytest tests/test_gl3v_lgbm_vorota_sha.py -q; git status --porcelain -- models_v2 tests docs data
EXPECT: 17 passed; вне владения листа изменений нет
EVIDENCE: «17 passed»; в git status только новые пути (nh22, nh/h22 и новые пакеты соседних листов волны), изменённых существующих файлов нет.

## G11 — стиль и проверка
CHECK: python3 -m py_compile models_v2/gl3v/lgbm_nh22/*.py tests/test_gl3v_lgbm_nh22.py; wc -l models_v2/gl3v/lgbm_nh22/*.py
EXPECT: компиляция без ошибок; каждый файл ≤ 500 строк
EVIDENCE: «compiled»; максимум 161 строка в пакете, 365 в тестах. Отступление: `pyflakes` в окружении не установлен (заменён py_compile).

## ABANDON
(нет)

## Реестр
закрыто 11 из 11

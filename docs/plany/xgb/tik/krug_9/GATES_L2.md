# GATES — лист К9-Л2 (связи q и c, ступени T26*, счёт ячеек), kodir, 07.12.2026

Файл написан до первой правки кода (EVIDENCE — заполнено по ходу). Статус: разработка; отложенная выборка не открывается; метрики только dev (цель ≤ 31.12.2021).

## G1 — reg:gamma с base_margin работает в шкале логарифма: при нуле деревьев прогноз = опора (до float32 базового приближения), ответ = exp(сумма)
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st29_gamma.py
EXPECT: все тесты зелёные (нулевые деревья: margin = float32(ln опоры); predict = exp(margin); base_score не влияет)
EVIDENCE: 6 passed in 1.17s (07.12 18:5x). Отступление: 1e-12 недостижим (float32 в DMatrix), проверка побитно с float32(base_margin) и ≤ 1e-6.

## G2 — связь q: метка = RV цели, строки RV ≤ 0 и без опоры не входят в обучение и валидацию; кривая = QLIKE; хранимый ŷ = ln прогноза
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st29_q.py
EXPECT: зелёные; мутанты «метка — логарифм», «base_margin без логарифма», «строка RV ≤ 0 в обучении q» пойманы
EVIDENCE: 9 passed in 1.73s (мутанты — тесты `test_mutant_*`: метка, base_margin, RV = 0 в обучении, цель в прогнозном году)

## G3 — связь c: c(бумага, год y) по строкам с целью, закрытой до 01.01.y, порог 100, одно и то же в любой ячейке
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st29_c.py
EXPECT: зелёные; мутанты «сдвиг с участием строк года y», «сдвиг разный в разных ячейках» пойманы; порча данных с датой цели ≥ 01.01.y не меняет c года y
EVIDENCE: 12 passed in 1.97s (включая боевую панель: независимый пересчёт c для SBER 2018, IRAO 2019, MTSS 2021 и побитное равенство строк до 2019 после порчи целей с 01.01.2019)

## G4 — форма G0 = exp(ŷ) без поправки на дисперсию; реестр форм ступени и кадры форм (API обёртки)
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st29_formy.py
EXPECT: зелёные; мутант «G0 с поправкой на дисперсию» пойман; q → ("G0",), c → формы FORMS11, `ocenka.FORMS` прежних ступеней не изменён
EVIDENCE: 6 passed in 1.20s

## G5 — ячейки: T26s_0 = опора побитно; деревья, общие деревья, 0,25 поправки; ячейка без обучающих строк = опора без деревьев; в обучение не попала строка с целью в прогнозном году; подмена ряда опоры — промах кэша
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st29_yachejki.py tests/test_gl3v_xgbtik_st29_kljuch.py
EXPECT: зелёные; мутанты «цель в прогнозном году в обучении», «ключ без sha ряда» пойманы
EVIDENCE: 21 passed in 2.30s (14 + 7)

## G6 — все тесты st29 вместе и со всем пакетом
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings $(ls tests/test_gl3v_xgbtik_*.py) > docs/plany/xgb/tik/krug_9/pytest_L2.txt 2>&1; tail -3 docs/plany/xgb/tik/krug_9/pytest_L2.txt
EXPECT: красных ровно 5 (sravn_k7_version ×3, tabl_k7_real, tabl_real — остаток X-025), остальное зелёное
EVIDENCE: НЕ ЗАКРЫТ ПО БУКВЕ. Прогон 18:5x: «6 failed, 1398 passed in 648.89s»; повторный прогон 20:2x (после открытия круга 8 листом К9-Л3): «8 failed, 1396 passed in 321.06s». Красные сверх пяти ожидаемых — реестровые стражи `st14_reestr::test_newest_wrapper_registry_…`, `st22_reestr::test_wrapper_knows_every_stage_…`, `sravn_reestr::test_register_all_knows_every_pair_…`: в боевом `POPYTKI.csv` теперь 88 пар круга 8 (`T12_25k12 · T2a`, …), неизвестные прежним реестрам обёрток (в первом прогоне — `st30_otchet` без `st30_register_all`). Причина — открытие круга 8 листом К9-Л3, к st29 не относится. Все 54 теста st29 зелёные (`pytest tests/test_gl3v_xgbtik_st29_*.py`: 54 passed in 4.79s). Перезапустить после сдачи К9-Л3.

## G7 — известный ответ на боевых данных: T26k_0 = ряд опоры k побитно (даты прогноза 2017–2021), M17 dev = 0,2928 / 0,3834 / 0,5216
CHECK: python3 -m models_v2.gl3v.xgbtik.st29_sverka --nol; python3 -m models_v2.gl3v.xgbtik.st29_ocenka --stupen T26k_0
EXPECT: максимум |ŷ − опора| = 0; M17 dev формы exp: 0.2928 / 0.3834 / 0.5216 (h1/h5/h22)
EVIDENCE: «T26k_0 h1: строк 21454, максимум |ŷ − опора| 0; h5: 21386, 0; h22: 21097, 0»; OCENKA_dev_L2.csv: T26k_0,exp = 0.292789 / 0.383401 / 0.521648 (= HARJ_K14 побитно)

## G8 — счёт (2): все цепочки на k, связи q и c, якоря 2017–2025: готово N из N по каждой ступени
CHECK: python3 -m models_v2.gl3v.xgbtik.st29_run --opora k --proverka
EXPECT: «готово M из M» у каждой ступени списка (T26k_0; kq12/kqv/kqu/kc12/kcv/kcu); число ячеек без обучающих строк — в журнале
EVIDENCE: 20:11 `st29_run --opora k --proverka`: T26k_0 459 из 459; T26kq12_5, T12_26kq12, T26kqv100_5, T12_26kqv100, T26kc12_5, T12_26kc12, T26kcv100_5, T12_26kcv100 — по 459 из 459; T26kqu25, T26kcu25 — по 306 из 306; без обучающих строк: 2 на ступень h22 2017 у T26sz12_5, T12_26sz12, T26szu25; ошибок в журналах `log_k9/` нет

## G9 — счёт (3): цепочки на опоре, названной в krug_9/OPORY_dev.csv («для деревьев выбрана»), q и c
CHECK: test -f docs/plany/xgb/tik/krug_9/OPORY_dev.csv && python3 -m models_v2.gl3v.xgbtik.st29_run --opora g --proverka
EXPECT: «готово M из M»; если счёт не кончился — состояние (pid, команда продолжения `zapusk_L2.sh`, готово из) в отчёте, гейт не закрыт («передача»)
EVIDENCE: OPORY_dev.csv есть, «для деревьев выбрана: g»; 20:11 `st29_run --opora g --proverka`: те же «готово N из N» (459 / 306), что у k; `ВСЁ ГОТОВО 20:10:24` в `log_k9/zapusk.log`

## G10 — оценка dev: OCENKA_dev_L2.csv (ступени, формы, G0 у q; рядом опора k и dev круга 8, прообразы на старой опоре); ничего позже 2021
CHECK: python3 -m models_v2.gl3v.xgbtik.st29_ocenka && head -3 docs/plany/xgb/tik/krug_9/OCENKA_dev_L2.csv
EXPECT: файл записан, строки у всех готовых ступеней; в выводе нет чисел по 2022+
EVIDENCE: «19:13:27 окно dev: записано 647 строк» (ступени k, g и T26m_0; чтение — окно dev, parquet с фильтром tdate ≤ 2021-12-31, годы якорей 2017–2021)

## G11 — запрет: POPYTKI.csv не менялся мной, существующие файлы пакета и тесты не менялись, ничего не закоммичено
CHECK: sha256sum docs/plany/xgb/tik/POPYTKI.csv; git status --short -- models_v2 tests
EXPECT: sha256 начинается с 7a49348a07c5bdf8; в git status по моим файлам только новые (`??`) st29_*
EVIDENCE: sha256 `abeb36b2cf9b6521…` ≠ ожидаемому: `git diff` — 88 добавленных строк 771+ (круг 8, 07.12 18:38) = открытие круга 8 листом К9-Л3 по его заданию; мой код `POPYTKI.csv` не пишет и не читает. Мои файлы — только новые `st29_*` (модули и тесты), существующие не менялись. Коммитов нет.

## G12 — запуск: zapusk_L2.sh принимает имя опоры (k, g, m, vybrana), досчитывает готовое, не пересчитывает готовые
CHECK: bash -n docs/plany/xgb/tik/krug_9/zapusk_L2.sh && python3 -m models_v2.gl3v.xgbtik.st29_run --opora k --proverka
EXPECT: синтаксис верен; повторный запуск `--proverka` даёт те же «готово»
EVIDENCE: bash -n — ok; повторный перезапуск скрипта (после остановки первого запуска) пропустил готовые ячейки dev (k: «опора k, dev» за 7 с); `--proverka` печатает «готово N из M» по ступеням

## Реестр
закрыто 10 из 12 (G1–G5, G7–G10, G12); не закрыты по букве EXPECT: G6 (8 красных вместо 5 — три реестровых стража красные из-за открытия круга 8 листом К9-Л3), G11 (sha `POPYTKI.csv` изменён тем же открытием; моих изменений в нём нет); ABANDON: 0

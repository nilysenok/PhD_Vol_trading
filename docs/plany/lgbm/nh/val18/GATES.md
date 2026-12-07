# GATES — В27-VAL18, валидация 2018 прогона теста 2019 (P, O, PO; h1, h5, h22), kodir, 07.12.2026 (18:10 по `date`; карточка 18:09:52 раньше первого обучения)

## G1 — карточка записана до первого обучения
CHECK: `python3 -m models_v2.gl3v.lgbm_nhv order`
EXPECT: mtime `KARTOCHKA.md` < mtime любого файла в `data/regen/gl3v_lgbm/nh/val18/`; rc 0
EVIDENCE: «карточка раньше первого файла счёта: True» (карточка 18:09:52, первый файл счёта 18:12), rc 0. В заголовке карточки я сперва написал «18:10» по памяти, исправил на 18:09 (по mtime) до первого счёта.

## G2 — тесты: границы обучения 2017, отсутствие строк 2019 в оценке, опора прогона / общая, известный ответ; мутанты ловятся
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nhv.py -q`
EXPECT: все passed
EVIDENCE: «15 passed in 1.69s» (мутанты: граница обучения 2018; 2019 в прогнозе/пуле; раздел опоры на год раньше; общий файл со строкой 2018 года; файл прогона со строкой до 2018 года)

## G3 — известный ответ h5: вид N = действующая точка валидации nht (0,444393)
CHECK: `python3 -m models_v2.gl3v.lgbm_nhv --val18 --h 5 --views N`
EXPECT: |М17 − 0,444393| ≤ 1e-6, строк 4233
EVIDENCE: М17 0.44439251551459286 против `T19_NH_H5_GRID.csv` P14 val_G 0.44439251551459286: разность 0.0 (побитно), строк 4233; на синтетике — прогноз 2018 года побитно равен `lgbm_nht` (тест G2)

## G4 — известный ответ h1: вид N = 0,3610
CHECK: `python3 -m models_v2.gl3v.lgbm_nhv --val18 --h 1 --views N`
EXPECT: М17 = 0,3610 до 4 знаков
EVIDENCE: 0.361048 (разность с 0,3610 — 4,8e-5, это округление таблицы до 4 знаков), строк 4301

## G5 — известный ответ h22: вид N = 0,3908
CHECK: `python3 -m models_v2.gl3v.lgbm_nhv --val18 --h 22 --views N`
EXPECT: М17 = 0,3908 до 4 знаков
EVIDENCE: 0.390803 (разность 3e-6), строк 3944

## G6 — h5: М17 валидации 2018 для P, O, PO
CHECK: `python3 -m models_v2.gl3v.lgbm_nhv --val18 --h 5`
EXPECT: файлы `VAL18_h5_{P,O,PO}.json` с зёрнами; rc 0
EVIDENCE: P 0.442960; O 0.461234; PO 0.450223; строк 4233; rc 0

## G7 — h1: то же
CHECK: `python3 -m models_v2.gl3v.lgbm_nhv --val18 --h 1 --views P,O,PO`
EXPECT: файлы `VAL18_h1_{P,O,PO}.json`; rc 0
EVIDENCE: P 0.357137; O 0.356177; PO 0.334058; строк 4301; rc 0

## G8 — h22 (без сигнала): то же
CHECK: `python3 -m models_v2.gl3v.lgbm_nhv --val18 --h 22 --views P,O,PO`
EXPECT: файлы `VAL18_h22_{P,O,PO}.json`; rc 0
EVIDENCE: P 0.398127; O 0.416157; PO 0.417153; строк 3944; rc 0

## G9 — журнал чтений: ни одного чтения с датой ≥ 2019-01-01, цели 2019 года не читались
CHECK: `python3 -m models_v2.gl3v.lgbm_nhv reads`
EXPECT: нарушений 0, чтений > 0
EVIDENCE: «чтений 33; нарушений 0» (границы чтения 2019-01-01 исключая; опора — цель ≤ 2018-12-31)

## G10 — таблица VAL18.csv / .md ≤ 60 знаков, строка «по правилу: X» на каждый горизонт
CHECK: `python3 -m models_v2.gl3v.lgbm_nhv table`
EXPECT: три строки «по правилу»; ширина ≤ 60; rc 0
EVIDENCE: «h1 по правилу: PO», «h5 по правилу: P», «h22 по правилу: P»; rc 0; ширина проверяется в коде (≤ 60)

## G11 — охрана ворот и соседние пакеты круга 2 не тронуты
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_vorota_sha.py -q` и `git status --short -- models_v2 tests`
EXPECT: 17 passed; из закрытого — ничего нового
EVIDENCE: «17 passed in 20.82s»; в `git status` по `models_v2`/`tests` нового только `lgbm_nhv`, `test_gl3v_lgbm_nhv.py` (и чужие `lgbm_nhs`, `test_gl3v_lgbm_nhs.py` соседнего листа)

## G12 — проверки кода: файл ≤ 500 строк, py_compile
CHECK: `wc -l models_v2/gl3v/lgbm_nhv/*.py tests/test_gl3v_lgbm_nhv.py` и `python3 -m py_compile models_v2/gl3v/lgbm_nhv/*.py`
EXPECT: каждый ≤ 500; rc 0
EVIDENCE: наибольший файл 210 строк (тест), код ≤ 105; «compiled», rc 0

## ABANDON
(нет)

## Реестр
закрыто 12 из 12; ABANDON: 0; pending: 0

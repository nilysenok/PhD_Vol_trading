# GATES — В25-OPORA: PIT-опора новой HAR-J, kodir, 07.12.2026 16:31 (по `date`); закрыты 16:40

Все CHECK — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`. Тесты — `tests/test_gl3v_lgbm_nh_opora.py` (T).

## G1 — sha256 шести рядов HAR-J равны записанным в ZAPISKA_CHATAM.md
CHECK: python3 -m pytest T -q -k sha_ryadov
EXPECT: passed
EVIDENCE: 1 passed, 40 deselected (код 0)

## G2 — файлы опоры OPORA_h{1,5,22}.parquet, OPORA_T2019_h{1,5,22}.parquet и .json записаны
CHECK: python3 -m models_v2.gl3v.lgbm_nh && ls data/regen/gl3v_lgbm/nh/opora/*.parquet data/regen/gl3v_lgbm/nh/opora/*.json | wc -l
EXPECT: 12, код 0
EVIDENCE: OPORA_h1: 50889 / T2019_h1: 23841 / h5: 50821 / T2019_h5: 23841 / h22: 50532 / T2019_h22: 23841 строк; ls | wc -l = 12 (код 0)

## G3 — full: ключи, tp, rv, repl точно, f относительно ≤ 1e-9 к опубликованным рядам
CHECK: pytest T -q -s -k sovpadenie_full
EXPECT: passed, максимум расхождения напечатан
EVIDENCE: h1, h5, h22: строк 39492, max rel f = 0.000e+00; 3 passed

## G4 — прогон теста 2019 (2018–2019): то же сравнение с рядами T2019; строки ≤ 2017 равны общему файлу
CHECK: pytest T -q -s -k sovpadenie_t2019
EXPECT: passed
EVIDENCE: h1, h5, h22 T2019: строк 8602, max rel f = 0.000e+00; 3 passed (дополнительно -k 2026: 3 passed, сверка с Y2026)

## G5 — М17: шесть чисел чтения А и три чтения Б до шести знаков
CHECK: pytest T -q -k m17
EXPECT: 0,482459/0,729579/0,901400; 0,298536/0,407206/0,462513; Б 0,482583/0,730143/0,904356
EVIDENCE: 3 passed (round(x, 6) == ожидаемое для h1, h5, h22 в А, Б и тесте 2019)

## G6 — PIT: t_max < date и tp_max < date на всех строках (оценочных, обучающих, ранних), оба набора файлов
CHECK: pytest T -q -k pit
EXPECT: passed
EVIDENCE: 8 passed (в т.ч. независимый пересчёт n_train, t_max, tp_max из панели для 5 пар бумага–якорь)

## G7 — синтетика с известным ответом (независимая реализация, точная линейная связь, фильтр, порог 250, IRAO, rv = 0)
CHECK: pytest T -q -k sintetika
EXPECT: passed
EVIDENCE: 6 passed

## G8 — семь подложенных ошибок ловятся
CHECK: pytest T -q -k mutant
EXPECT: 7 passed
EVIDENCE: 7 passed (сдвиг признаков; маска до Y−1; множитель 1; лаг 12→1; фильтр по всем бумагам; T2019 на 2016; ранний якорь с целью в квартале)

## G9 — эталонный прогон движка HAR-J отдельным процессом: series_sha равна STUPENI.csv, мой f совпадает
CHECK: pytest T -q -k etalon (запускает docs/plany/lgbm/nh/opora/etalon_harj.py с PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=копия HAR-J)
EXPECT: 6 sha совпали (и моя побитно), f ≤ 1e-9
EVIDENCE: 1 passed; отдельный прогон: 165f5273 282617a0 fb4be6fc (full), 9712532c b2a640ee c2dc5e98 (T2019) = STUPENI.csv

## G10 — копия HAR-J не изменена
CHECK: GIT_OPTIONAL_LOCKS=0 git -C ../PhD_Vol_trading_gl3v_harj status --porcelain | diff - до.txt ; find ../PhD_Vol_trading_gl3v_harj/models_v2 -name __pycache__ | wc -l
EXPECT: пустой diff; 0
EVIDENCE: HARJ_SAME; 0 (и внутри test_etalon: состояние до и после равно)

## G11 — охрана ворот целая
CHECK: python3 -m pytest tests/test_gl3v_lgbm_vorota_sha.py -q
EXPECT: 17 passed
EVIDENCE: 17 passed, 13 warnings

## G12 — даты: отказ при дате или цели позже 2026-02-03; файл кода ≤ 500 строк; движок HAR-J не импортируется
CHECK: pytest T -q -k ohrana ; wc -l models_v2/gl3v/lgbm_nh/*.py
EXPECT: passed; каждый ≤ 500
EVIDENCE: 2 passed; наибольший файл build.py 127 строк; тест — 349 строк

## G13 — KAK_SDELANO.md и OTCHET_OPORA.md написаны, числа взяты из файлов
CHECK: РУЧНОЙ — текст
EVIDENCE: файлы написаны; числа — из OPORA_h*.json и вывода тестов

## ABANDON
(нет)

## Реестр
закрыто 13 из 13; ABANDON: 0; pending: 0

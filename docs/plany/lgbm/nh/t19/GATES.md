# GATES — В25-T19, тест 2019 отдельным прогоном по Т70, kodir, 07.12.2026 (16:30 по `date`)

## G1 — карточка с сеткой и правилом выбора записана до первого обучения
CHECK: `python3 -m models_v2.gl3v.lgbm_nht order`
EXPECT: mtime карточки < mtime любого файла `data/regen/gl3v_lgbm/nh/t19/*.parquet`; точек сетки h5 ≤ 27
EVIDENCE: «сетка 27 точек; карточка раньше первого ряда: True» (карточка 16:30:51, первый ряд 16:34:15; stat: 1796650254 < 1796650455), rc 0

## G2 — ни одна обучающая пара h5 не имеет цели позже 31.12.2017 (мутант «≤ 31.12.2018» ловится)
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nht.py -q -k train`
EXPECT: passed
EVIDENCE: «3 passed, 11 deselected» (test_train_pairs_end_2017, test_mutant_train_end_2018_is_caught, test_train_guard_refuses_empty_and_late_pair)

## G3 — выбор точки только по валидации 2018; тест 2019 один раз на объявленную строку (мутант «выбор по тесту» ловится)
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nht.py -q -k "select or opening"`
EXPECT: passed
EVIDENCE: «3 passed, 11 deselected»; журнал открытий `OPENINGS.jsonl`: 2 строки (16:34:14 P19, 16:34:15 P14)

## G4 — калибровка слоёв (КЛ1, вес среза) видит только 2018 год
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nht.py -q -k "pool or calib"`
EXPECT: passed
EVIDENCE: «5 passed, 9 deselected»

## G5 — известный ответ: тот же код с границей 31.12.2016 воспроизводит сохранённый ряд якоря 2019 GF175 побитно
CHECK: `python3 -m models_v2.gl3v.lgbm_nht check`
EXPECT: max |Δ ln f| = 0 на 4 284 строках 2019 года, три зерна
EVIDENCE: «{42: (0.0, 4284), 43: (0.0, 4284), 44: (0.0, 4284)}», rc 0

## G6 — h5 H5-T1: 27 точек валидации 2018, выбранная точка, тест 2019 — строки «выбор» и «действующие параметры»
CHECK: `python3 -m models_v2.gl3v.lgbm_nht h5`
EXPECT: файлы `T19_NH_H5_GRID.csv`, `T19_NH_H5.csv`; число открытий теста записано
EVIDENCE: выбрана P19 (16 листьев; 0,0138489; 100 деревьев), валидация 0,438574; тест 0,418938. Действующие (P14) на исправленном окне: валидация 0,444393, тест 0,386252. Открытий 2 (различных). Цель 0,372 НЕ взята. Файлы записаны.

## G7 — h1: два варианта рядом (б основной 0,2657; а 0,2648) из сохранённого
CHECK: `python3 -m models_v2.gl3v.lgbm_nht h1h22`
EXPECT: строки H1-T1 б / а, М17 теста 0,2657 / 0,2648 до 4 знаков
EVIDENCE: б 0,265737; а 0,264849 (T19_NH.csv)

## G8 — h22: окна подтверждены по коду, числа 0,4116 (б/с) и 0,3928 (с/с) воспроизведены из сохранённых рядов
CHECK: `python3 -m models_v2.gl3v.lgbm_nht h1h22`
EXPECT: М17 теста 2019 h22 б/с и с/с 0,4116 / 0,3928 до 4 знаков; обучений нет
EVIDENCE: б/с 0,411600; с/с 0,392764; `fit_problems` = [], max t⁺ обучения 2017-12-29 (T19_NH_CHECKS.csv); обучений нет

## G9 — таблица T19_NH.csv и .md (≤ 60 знаков), по бумагам отдельным файлом
CHECK: `bash -c 'n=0; while IFS= read -r l; do [ ${#l} -gt 60 ] && n=$((n+1)); done < docs/plany/lgbm/nh/t19/T19_NH.md; echo wide=$n'`
EXPECT: wide=0
EVIDENCE: «wide=0» (самая длинная строка 56 знаков); по бумагам — `T19_NH_BY_TICKER.csv`

## G10 — охрана и тесты
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_vorota_sha.py -q` и `python3 -m pytest tests/test_gl3v_lgbm_nht.py -q`
EXPECT: 17 passed охраны; все тесты nht passed
EVIDENCE: «17 passed»; «14 passed»

## G11 — данные позже 30.12.2019 не читаются, кроме цели строк 2019 года; отложенная выборка не открыта
CHECK: `python3 -m models_v2.gl3v.lgbm_nht reads`
EXPECT: журнал чтений: нарушений 0
EVIDENCE: «чтений 43; нарушений 0 []»

## ABANDON
(нет)

## Реестр
закрыто 11 из 11 (G1–G11 как проверки); цель h5 0,372 — не взята (это результат, не гейт); ABANDON: 0; pending: 0

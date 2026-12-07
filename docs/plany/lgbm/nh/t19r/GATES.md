# GATES — В31-T19R, kodir, 07.12.2026 19:46 (по `date`; до первого счёта); доказательства — 19:55

## G1 — карточка записана раньше любого файла счёта
CHECK: `test $(stat -f %m docs/plany/lgbm/nh/t19r/KARTOCHKA.md) -lt $(stat -f %m data/regen/gl3v_lgbm/nh/t19r/DRY_P.json) && echo ok`
EXPECT: ok
EVIDENCE: ok (карточка 19:45, первый счёт 19:48:14 по `date`)

## G2 — известный ответ: модель «по 2017» = ряд валидации 2018 вида P (max |Δ ln G| ≤ 1e-12)
CHECK: `python3 -m models_v2.gl3v.lgbm_nht6 --t19 --dry --data-root /Users/nilysenok/Developer/PhD_Vol_trading_gl3v` (строка `known_val18`)
EXPECT: keys_equal True, max ≤ 1e-12
EVIDENCE: `known_val18: ok=True max=0.000e+00` (4 233 строки на зерно; побитно)

## G3 — известный ответ: прогнозы 2019 года границей 2017 + замороженные слои = T19_P (f, F, G; без целей)
CHECK: та же команда (строка `known_t19`)
EXPECT: keys_equal True, max ≤ 1e-12
EVIDENCE: `known_t19: ok=True max=0.000e+00` (4 284 строки на зерно; f, F, G побитно)

## G4 — обучение по 2018 не содержит пар с целью позже 31.12.2018; число строк больше, чем «по 2017»
CHECK: та же команда (строка `dry`) и тест `test_train_pairs_end_2018_and_more_rows_than_2017`
EXPECT: n_2017 = 15154, n_2018 > n_2017
EVIDENCE: по 2017: 15 154, по 2018: 19 472 (на каждом зерне); `train_max_tp` 2018-12-29 (DRY_P.json); тест passed

## G5 — слои заморожены из файла круга 3, не переоцениваются
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nht6.py -q -k "frozen or layers"`
EXPECT: passed
EVIDENCE: 3 passed в составе 16 passed (19:55)

## G6 — опора: обучающие строки (в т.ч. 2018) — общий файл, строки 2019 — файл прогона; PIT
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nht6.py -q -k opora`
EXPECT: passed
EVIDENCE: 3 passed в составе 16 passed

## G7 — dry не читает цели 2019 года (в памяти NaN), потерь не считает, замок не ставит
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nht6.py -q -k dry` и `ls data/regen/gl3v_lgbm/nh/t19r | grep -c lock`
EXPECT: passed; 0
EVIDENCE: passed; в каталоге только DRY_P.json, замков 0

## G8 — ворота `--t19`: отказ без строки разрешения / при чужом sha / при повторе; запись OPENINGS_T3.jsonl; ряд date, ticker, tp, rv, F, G, seed
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nht6.py -q -k gate`
EXPECT: passed
EVIDENCE: passed (в составе 16 passed)

## G9 — путь `--t19` исполняется на настоящих классах (не подделках)
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nht6.py -q -k real_classes`
EXPECT: passed
EVIDENCE: passed (реальные `LGBMRegressor.fit` 6 вызовов, `fit.Design` из `lgbm_nh5`, `layer.attach`, `Ly.xs` — обёртки-счётчики над настоящими функциями)

## G10 — мутанты ловятся (цель в 2019 году; слои переоценены; опора из файла прогона на строке 2018)
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nht6.py -q -k mutant`
EXPECT: passed; при подмене `spec.TRAIN_END` на 2019-12-30 — падает 10 тестов, при `HIDE_FROM` 2019-12-31 — 2
EVIDENCE: 3 passed; подмены в коде: 10 failed / 2 failed (затем возвращены, 16 passed)

## G11 — охрана ворот и формат
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_vorota_sha.py -q`; `python3 -m pytest tests/test_gl3v_lgbm_nht6.py -q`; `git status --short`
EXPECT: 17 passed; все passed; новые пути только во владении
EVIDENCE: 17 passed; 16 passed; новые пути: models_v2/gl3v/lgbm_nht6/, tests/test_gl3v_lgbm_nht6.py, docs/plany/lgbm/nh/t19r/, data/regen/gl3v_lgbm/nh/t19r/ (`data/regen/gl3v/UPR8/` — до листа, не моё)

## G12 — `--t19` на настоящих данных не запущен; команда, идентификатор и sha в отчёте
CHECK: `ls data/regen/gl3v_lgbm/nh/t19r`; `python3 -m models_v2.gl3v.lgbm_nht6 --sha`
EXPECT: нет T19R_*, нет замка `.lock`; sha напечатан
EVIDENCE: DRY_P.json; sha 78baf1f47bad3fe41396359c95ef1d1976114209ac7d30e9a9472632b91a4bba

## Реестр
закрыто 12 из 12; ABANDON: 0; pending: 0

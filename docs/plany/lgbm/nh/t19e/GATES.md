# GATES — В29-T19E, h5 теста 2019: смеси видов (28 кандидатов), kodir, 07.12.2026 (19:23 по `date`; карточка 19:23:01 раньше первого счёта; в первой записи я написал «19:24» по памяти, исправил по mtime)

Свою ошибку не нашёл, кроме указанной в заголовке (время «на глаз»). Команды ниже — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`, префикс `E` = `python3 -W ignore -m models_v2.gl3v.lgbm_nht5`.

## G1 — карточка раньше первого файла счёта
CHECK: `E order`
EXPECT: «карточка раньше первого файла счёта: True», rc 0
EVIDENCE: «карточка раньше первого файла счёта: True», rc 0 (19:29:24, до `--val18`)

## G2 — тесты нового пакета
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nht5.py -q`
EXPECT: все passed
EVIDENCE: «17 passed in 19.39s» (смесь = среднее ln, один член = ряд побитно, слой S: известный ответ, мутанты: строка 2019 в выборе / вес S видит незакрытую пару / обучающая пара с целью 2018 / замок, отказ, сухой прогон). Соседние `test_gl3v_lgbm_nhv.py` + `test_gl3v_lgbm_nh5.py`: 34 passed (не правились).

## G3 — известный ответ: члены N, P, O, PO = ряды lgbm_nhv; смесь `P` = ряд `P`
CHECK: `E --val18`
EXPECT: разности ≤ 1e-12, строк 4233
EVIDENCE: N, P, O, PO и смесь P: max|Δ| 0.000e+00 (побитно), строк 4233; допуск 1e-12 записан в `spec.KNOWN_TOL`; «известный ответ: OK»

## G4 — таблица валидации: 28 кандидатов, ширина ≤ 60, строка «по правилу: X»
CHECK: `E table`
EXPECT: `VAL18_SMESI.csv` 28 строк, `.md` ≤ 60 знаков, строка «по правилу:»; rc 0
EVIDENCE: rc 0; csv — 28 строк данных (29 с заголовком); максимальная ширина строки md 48 знаков; «по правилу: N+P_S» (М17 0,430781; следующая `P_S` 0,431581 — разность 0,19 % > 0,1 %, группа равных — один кандидат)

## G5 — журнал чтений валидации: цели 2019 года не читались
CHECK: `E reads`
EXPECT: «нарушений 0», rc 0
EVIDENCE: «чтений 5; нарушений 0», rc 0

## G6 — `--t19 --cand X` отказывает без разрешения до чтения данных, ничего не пишет
CHECK: `E --t19 --cand N+P_S --data-root /Users/nilysenok/Developer/PhD_Vol_trading_gl3v`
EXPECT: отказ, rc 3, нет замка и результата
EVIDENCE: «отказ --t19 …: нет строки H5-T2.N+P_S.t19 в VOROTA.csv», rc 3; в `data/regen/gl3v_lgbm/nh/t19e/` файлов замка и `T19E_*` нет (только READS_VAL18.json, VAL18_CHLENY.parquet, VAL18_SMESI.json, DRY_N+P_S.json)

## G7 — сухой прогон пути `--t19` на настоящих данных до границы оценки 2019 года
CHECK: `E --t19 --cand N+P_S --dry --data-root /Users/nilysenok/Developer/PhD_Vol_trading_gl3v`
EXPECT: окружение, опора, члены, слои 2018 пройдены; потерь 2019 нет; rc 0; замка нет
EVIDENCE: 19:31 (повтор после финальной правки кода), rc 0: «М17 вал.18 N+P_S 0.430781 (строк 4233, Δ к таблице 0.0); N+P 0.443207 (Δ 0.0); убрано строк 2019 из памяти 4284 (без опоры 0); потерь 2019 нет; нарушений чтения 0»; замка нет; `DRY_N+P_S.json`: loss_2019_computed false, n_train 15154 по зёрнам у N и P

## G8 — sha кода для строки ворот
CHECK: `E --sha` (дважды)
EXPECT: sha256, одинаковый
EVIDENCE: `f4eeda9b9ece97adb7238a15a9a951937b2447a5400c424555848300159def9e` оба раза

## G9 — существующее не тронуто, охрана замыканий ворот цела
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_vorota_sha.py -q` и `git status --short`
EXPECT: 17 passed; новые пути только во владении листа
EVIDENCE: «17 passed»; новые пути: `docs/plany/lgbm/nh/t19e/`, `models_v2/gl3v/lgbm_nht5/`, `tests/test_gl3v_lgbm_nht5.py` (и `data/regen/gl3v_lgbm/nh/t19e/`, вне git); `data/regen/gl3v/UPR8/` — чужой, был до листа

## G10 — размеры файлов
CHECK: `wc -l models_v2/gl3v/lgbm_nht5/*.py tests/test_gl3v_lgbm_nht5.py`
EXPECT: каждый ≤ 500 строк
EVIDENCE: максимум 290 (тест), код — 194 (`t19.py`)

## ABANDON
(нет)

## Реестр
закрыто 10 из 10; ABANDON: 0; pending: 0

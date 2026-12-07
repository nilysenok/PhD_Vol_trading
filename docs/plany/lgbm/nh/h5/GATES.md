# GATES — В26-H5, h5 на новой опоре (три вида, dev), kodir, 07.12.2026 (16:48 по `date`; карточка mtime 16:48:02)

## G1 — карточка записана до первого обучения
CHECK: `python3 -m models_v2.gl3v.lgbm_nh5 order`
EXPECT: mtime карточки < mtime любого файла `data/regen/gl3v_lgbm/nh/h5/*.parquet`; rc 0
EVIDENCE: «карточка раньше первого файла счёта: True» (карточка 16:48:02, первый ряд 16:50), rc 0. Заголовок карточки говорит «16:50» — ошибка текста, верно 16:48 (по stat).

## G2 — известный ответ: код без опоры воспроизводит сохранённый dev-ряд H5-7.SREZ
CHECK: `python3 -m models_v2.gl3v.lgbm_nh5 equal`
EXPECT: max |Δ ln G| ≤ 1e-12 (и по F) на трёх зёрнах и ансамбле; М17 dev 0,361472; rc 0
EVIDENCE: keys_equal true, rv_max 0.0, F и G по зёрнам 42/43/44 и ансамблю 0.0 (побитно), М17 dev 0.361472, строк 21386; «equal: OK»

## G3 — PIT опоры, согласованность, ключи, сдвиг; мутанты ловятся
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nh5.py -q -k "pit or identity or align or mutant"`
EXPECT: passed (мутанты: внутривыборочная опора, сдвиг опоры на строку вперёд, сдвиг ключей, граница обучения)
EVIDENCE: «7 passed, 12 deselected». На настоящей опоре dev: тождество, PIT, ключи, tp/rv и постоянство коэффициента дня (170 групп бумага × якорь, разброс ≤ 4e-16) проходят при чтении

## G4 — вид O: строки без опоры вне обучения; мутант «строка без опоры в обучении» ловится
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nh5.py -q -k "no_opora or view_o"`
EXPECT: passed
EVIDENCE: «3 passed, 16 deselected»

## G5 — три вида на dev: 27 обучений, ряды записаны, М17 dev посчитан
CHECK: `python3 -m models_v2.gl3v.lgbm_nh5 dev`
EXPECT: файлы `DEV_{P,O,PO}.parquet`; чтения: входы ≤ 2021-12-31, опора ≤ 2021-12-31; rc 0
EVIDENCE: P 0,369732; O 0,388278; PO 0,386935 (действующая 0,361472); по 9 обучений на вид; журнал чтений в `data/regen/gl3v_lgbm/nh/h5/DEV_META.json` (границы 2022-01-01 исключая, опора ≤ 2021-12-31); rc 0

## G6 — таблица VIDY.csv/.md: ≤ 60 знаков, строки действующей и новой HAR-J, справка 2019
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nh5.py -q -k table`
EXPECT: passed; ширина строк `VIDY.md` ≤ 60
EVIDENCE: «1 passed, 18 deselected»; строка HAR-J нов. 0,383401 = известному ответу BYLO.md (проверка в коде, допуск 1e-6)

## G7 — команды --full и --t19: отказ без строки разрешения, замок, одноразовость; на синтетике проходят
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nh5.py -q -k "full or t19 or lock"`
EXPECT: passed; на настоящих данных не запускались
EVIDENCE: «7 passed, 12 deselected»; на настоящих данных обе команды без строки в VOROTA.csv: rc 3, «данные не читались». Загрузчики full и t19 проверены чтением без обучения (формы 50 821 и 23 841 строка)

## G8 — охрана замыканий ворот и соседние пакеты не тронуты
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_vorota_sha.py -q`
EXPECT: 17 passed
EVIDENCE: «17 passed»

## G9 — файлы кода ≤ 500 строк, git status: изменения только во владении
CHECK: `wc -l models_v2/gl3v/lgbm_nh5/*.py tests/test_gl3v_lgbm_nh5.py; git status --short`
EXPECT: ≤ 500 строк; только владение листа
EVIDENCE: максимум 280 строк (тест), 206 (vorota.py); отслеживаемых изменений 0; новые каталоги — только `lgbm_nh5`, `nh/h5`, тест, данные (прочие `??` — чужие листы)

## Реестр
закрыто 9 из 9

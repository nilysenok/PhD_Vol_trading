# GATES — В26-TIK, kodir, 07.12.2026 16:47:55 (время файла; в первой версии ошибочно стояло 16:52; карточка — `KARTOCHKA.md`)
Все команды — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; `R=/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`. Состояние на 17:30 по `date`.

## G1 — охрана замыканий ворот цела
CHECK: python3 -m pytest tests/test_gl3v_lgbm_vorota_sha.py -q
EXPECT: 17 passed
EVIDENCE: 17 passed, 13 warnings in 24.91s (17:29)

## G2 — тесты пакета, включая мутанты (опора внутривыборочная; цель опоры сдвинута; дата цели иная; строка без опоры в обучении; строка оценки без опоры; нет деревьев при малой выборке)
CHECK: python3 -m pytest tests/test_gl3v_lgbm_nhtik.py -q
EXPECT: все passed, 0 failed
EVIDENCE: 17 passed in 3.05s (17:29). До правки `init_score` → вычитание тест test_zero_init_equals_no_init_known_answer падал (f 0,0050 против 0,0106) — настоящая находка

## G3 — известный ответ: тот же код БЕЗ опоры (с маской IRAO) воспроизводит сохранённые ряды по тикерам (h22 H40 шаг 2017 seed 42; h5 H5-22 якорь 2017 seed 42) побитно
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_nhtik --data-root $R --known
EXPECT: known: DONE, max |Δ ln F| = 0
EVIDENCE: known h22 H40: строк 4284, max |Δ ln F| = 0.0, побитно True; known h5 H5-22: строк 8602, max |Δ ln F| = 0.0, побитно True; known: DONE (17:03, после последней правки shag.py)

## G4 — опора выровнена с панелями h22, h5: ключи, rv, даты цели равны; t_max, tp_max раньше даты; пропусков опоры в 2017–2021 нет (h1 — выравнивание внутри `--fit --h 1`: отказ при расхождении)
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_nhtik --data-root $R --align
EXPECT: align: DONE
EVIDENCE: align h22: пар 32052, с опорой 26405, без опоры в 2017–2021: 0, PIT-нарушений 0; align h5: пар 32341, с опорой 26758, 0, 0; align: DONE (17:29)

## G5 — h22 по тикерам: 15 шагов (17 моделей на шаг, 255 обучений), ряды на диске
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_nhtik --data-root $R --status
EXPECT: h22 15/15
EVIDENCE: h22 15/15 (17:29)

## G6 — h5 по тикерам: 9 шагов (153 обучения)
CHECK: то же --status
EXPECT: h5 9/9
EVIDENCE: h5 9/9 (17:29)

## G7 — h1 по тикерам (без TR): 15 шагов (255 обучений)
CHECK: то же --status
EXPECT: h1 15/15
EVIDENCE: pending — на 17:29 h1 8/15 (процесс идёт, машина перегружена: load 35–45, шаг до 451 с)

## G8 — таблица TIK.csv / TIK.md (≤ 60 знаков), числа из рядов
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_nhtik --data-root $R --table; python3 -c проверка ширины
EXPECT: таблица записана с h22, h5, h1; ширина ≤ 60
EVIDENCE: pending — записана без h1 (строки h22, h5, HAR-J); после h1 повторить `--table`

## G9 — S0_ITOG.md собран из файлов, у каждого числа путь
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_nhtik --data-root $R --s0-itog; сверка с OTCHET_V16_S0b.md (111 из 211; −17,15 / −4,11 %)
EXPECT: s0-itog: DONE; числа совпали с отчётом
EVIDENCE: s0-itog: DONE (17:10); 111 заглядывают из 211, чисто 98, неясно 2; as-of 191 / 20; h22 S0-1 сама 0,5089 (−17,2 %), членом 0,4523 (−4,1 %) — совпало с OTCHET_V16_S0b.md п. 2; строки без исключения IRAO в сводку добавить после G10

## G10 — чистая S0 h22 без исключения IRAO, dev, 15 шагов; М17 dev напечатан
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_nhtik --data-root $R --s0-status; --s0-score
EXPECT: s0 h22 15/15; строка ряда
EVIDENCE: pending — на 17:29 первый шаг не завершён (процесс получает ~2–4 % процессора при нагрузке 35–45)

## G11 — команда --full для чистой S0 h22: отказ без строки в VOROTA.csv, замок, ничего не читает; проверено на синтетике; читатель --full при пределе 31.12.2021 даёт ту же матрицу, что dev-путь
CHECK: python3 -m pytest tests/test_gl3v_lgbm_nhtik.py -q -k full
EXPECT: passed
EVIDENCE: 6 passed, 11 deselected (17:29); `--full` на настоящих данных не запускался

## G12 — чистая S0 h1 на dev (или запись, чего не хватает)
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_nhtik --data-root $R --s0-status
EXPECT: s0 h1 15/15 или запись причины
EVIDENCE: pending — запуск стоит в цепочке после S0 h22; `lgbm_s0.fit.build_matrix(root, "S0-1", 1)` код допускает без правок (`spec_for(1)`), но не проверено счётом

## G13 — границы дат: ни одна прочитанная строка позже 31.12.2021 (опора, панели); --full читает не позже 2026-02-03
CHECK: python3 -m pytest tests/test_gl3v_lgbm_nhtik.py -q -k limit
EXPECT: passed
EVIDENCE: 3 passed (17:29)

## G14 — файл ≤ 500 строк, функция ≤ 40; существующие файлы не изменены
CHECK: git status --short -- models_v2 tests | grep -v "nhtik\|nh1\|nh5\|nh22"; wc -l models_v2/gl3v/lgbm_nhtik/*.py
EXPECT: чужих изменений нет; каждый файл < 500
EVIDENCE: вывод пустой (чужих изменений нет); наибольший файл 153 строки (17:29)

## ABANDON
(нет; G7, G8, G10, G12 — не завершены по времени и загрузке машины, не отброшены)

## Реестр
закрыто 10 из 14; ABANDON: 0; pending: 4 (G7, G8, G10, G12)

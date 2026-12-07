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
EVIDENCE: h1 15/15 (19:02, лог `log_fit_h1.txt`; процессов листа нет — `ps` пусто)

## G8 — таблица TIK.csv / TIK.md (≤ 60 знаков), числа из рядов
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_nhtik --data-root $R --table; python3 -c проверка ширины
EXPECT: таблица записана с h22, h5, h1; ширина ≤ 60
EVIDENCE: --table (19:03): строки h1 сама 0.2977 (-11.17 %, 0/17, без 2020 -12.36), ½+½ 0.2746 (-2.52 %, 3/17, -3.03), HAR-J 0.2928 (-9.32 %); база h1 OBA 0,2678; максимум ширины строки TIK.md = 56 знаков (≤ 60)

## G9 — S0_ITOG.md собран из файлов, у каждого числа путь
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_nhtik --data-root $R --s0-itog; сверка с OTCHET_V16_S0b.md (111 из 211; −17,15 / −4,11 %)
EXPECT: s0-itog: DONE; числа совпали с отчётом
EVIDENCE: s0-itog: DONE (17:10); 111 заглядывают из 211, чисто 98, неясно 2; as-of 191 / 20; h22 S0-1 сама 0,5089 (−17,2 %), членом 0,4523 (−4,1 %) — совпало с OTCHET_V16_S0b.md п. 2; строки без исключения IRAO дописаны в S0_ITOG.md 07.12 19:07 после G10 (--s0-itog повторён 19:03: DONE; он пересобирает файл без этих строк — дописаны вручную после)

## G10 — чистая S0 h22 без исключения IRAO, dev, 15 шагов; М17 dev напечатан
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_nhtik --data-root $R --s0-status; --s0-score
EXPECT: s0 h22 15/15; строка ряда
EVIDENCE: s0 h22 15/15 (19:02). --s0-score (19:07): известный ответ с исключением max |Δ ln F| = 0.0, побитно True; S0-1 с исключением сырой М17 0.5441, сама -17.15 %, членом -4.11 %, бумаг 0, без 2020 -5.62 % (= прежнее -17,2 / -4,1); БЕЗ исключения сырой М17 0.5242, сама -12.56 %, членом -2.91 %, бумаг 0, без 2020 -3.66 %. Находка: до правки `--s0-score` падал IndexError (`F.load` отдаёт кортеж) — правка `s0score.known`, тест test_s0score_known_reads_saved_series_from_load_tuple (падал до правки)

## G11 — команда --full для чистой S0 h22: отказ без строки в VOROTA.csv, замок, ничего не читает; проверено на синтетике; читатель --full при пределе 31.12.2021 даёт ту же матрицу, что dev-путь
CHECK: python3 -m pytest tests/test_gl3v_lgbm_nhtik.py -q -k full
EXPECT: passed
EVIDENCE: 6 passed, 11 deselected (17:29); `--full` на настоящих данных не запускался

## G12 — чистая S0 h1 на dev (или запись, чего не хватает)
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_nhtik --data-root $R --s0-status
EXPECT: s0 h1 15/15 или запись причины
EVIDENCE: s0 h1 15/15 (19:02). --s0-score: М17 S0-1 h1 сырой 0.3158 против H1-5.OBA 0.2678, эффект -17.93 % (без слоёв; OBA — с TR, диапазоном, K1p). Находка 2: обучены 5 шагов × 3 зерна (15), но для h1 схема P — якоря 2017/2019/2021 (тест Y и Y+1); `s0.load` склеивал перекрывающиеся шаги → «дубли ключей» (17170 из 38624). Оценка идёт по якорям (`s0score.anchors`, тест test_s0_h1_anchor_steps_have_no_duplicate_keys, падал до правки); 6 из 15 обучений (2018, 2020) лишние — ошибка моего s0.run, в счёт не входят. s0.py не менял (его хэш — в ключах рядов и в sha)

## G13 — границы дат: ни одна прочитанная строка позже 31.12.2021 (опора, панели); --full читает не позже 2026-02-03
CHECK: python3 -m pytest tests/test_gl3v_lgbm_nhtik.py -q -k limit
EXPECT: passed
EVIDENCE: 3 passed (17:29)

## G14 — файл ≤ 500 строк, функция ≤ 40; существующие файлы не изменены
CHECK: git status --short -- models_v2 tests | grep -v "nhtik\|nh1\|nh5\|nh22"; wc -l models_v2/gl3v/lgbm_nhtik/*.py
EXPECT: чужих изменений нет; каждый файл < 500
EVIDENCE: вывод пустой (чужих изменений нет); наибольший файл 153 строки (17:29)

## Дополнение 19:10 (В28-TIK2)
G2 повторён: 19 passed (2 новых теста: `known` читает кортеж `F.load`; h1 по якорям без дублей). G1: 17 passed (охрана + nhtik вместе 36 passed). G14 повторён: наибольший файл 156 строк (s0full.py); чужие `nhs`, `nhv`, `nh1/env.py` в дереве — листов-соседей, не мои.

## ABANDON
(нет; G7, G8, G10, G12 закрыты 07.12 19:02–19:07)

## Реестр
закрыто 14 из 14; ABANDON: 0; pending: 0

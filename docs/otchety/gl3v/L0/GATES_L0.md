# GATES L0 — общий модуль оценки gl3-v (Ж-309, 26.11.2026)

S = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/L0` (скрипты автора). Запуск — из корня репозитория.
Статус: «закрыто 11 из 11» ниже; тесты pytest и мутации — за тестировщиком.

## G1 — таблица 1: 9 из 12 чисел до 4 знаков, 3 не расходятся «без причины»
CHECK: `python3 -m models_v2.gl3v.common.check --repro`
EXPECT: rc 0; «совпало с печатью 9 из 12 (ожидается 9)»; три расхождения (LightGBM h=5, Гибрид h=5, Гибрид h=1) помечены причинами А1 §1.1–1.2.
EVIDENCE: rc 0. D1 (модуль): HAR-J 0,5241 / 0,7958 / 0,9608; XGBoost 0,4002 / 0,9555 / 1,1274; LightGBM 0,3784 / **1,6290** / 0,8702; Гибрид 0,3796 / 0,7979 / 0,8876. «OK совпало с печатью 9 из 12»; расхождения: LightGBM h=5 (печать 0,821 = столбец qlike_corrected ×0,504, прогнозов нет), Гибрид h=5 (0,762 = ×0,955), Гибрид h=1 (0,376 ≈ V5_Combined, сохранённый V1 даёт 0,3796). Итог: ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ.

## G2 — D1 и D2 модуля равны A1 по всем 12 ячейкам (6 знаков)
CHECK: `PYTHONPATH=. python3 $S/vs_a1.py`
EXPECT: «ячеек с расхождением > 6e-7: 0».
EVIDENCE: «макс. расхождение D1/D2 с А1: 4.5e-07 ячеек с расхождением > 6e-7: 0» (расхождение — округление CSV А1 до 6 знаков).

## G3 — DM как у А1
CHECK: `python3 -m models_v2.gl3v.common.check --repro` (строки DM)
EXPECT: простое t 13,55 / 0,16 / 7,03 и NW (лаг max(h−1,1), дневной ряд) 4,19 / 0,05 / 1,93; n = 39 488.
EVIDENCE: h=1 simple 13,5527, NW(лаг 1) 4,1891; h=5 simple 0,1600, NW(лаг 4) 0,0546; h=22 simple 7,0338, NW(лаг 21) 1,9335; n = 39 488 у всех. Рядом: NW-auto (лаг 8) 3,7907 / 0,0518 / 2,2076; Дрисколл–Края 4,1846 / 0,0473 / 1,9311. Все «OK».

## G4 — цель панели = rv_actual сохранённых прогнозов
CHECK: `python3 -m models_v2.gl3v.common.check --repro` (строки «цель панели»)
EXPECT: макс. расхождение 0,0 на всех строках 2017–2025 для h = 1, 5, 22.
EVIDENCE: «OK цель панели = rv_actual, h=1 … строк 39934 … 0.0; h=5 … 39866 … 0.0; h=22 … 39577 … 0.0».

## G5 — scope dev без 2022+
CHECK: `python3 -m models_v2.gl3v.common.check --scope-guard`
EXPECT: rc 0; строк ≥ 2022 нет, t⁺ ≤ 2021-12-31; `assert_scope(full,'dev')` поднимает ScopeError; неизвестный scope — ValueError.
EVIDENCE: «dev: строк 32426, дат 2014-06-09…2021-12-30, макс. t⁺ 2021-12-30»; три «OK»; ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ.

## G6 — реестр только дополняется, проверка по id, отказ при дубле
CHECK: `PYTHONPATH=. python3 $S/known_answers.py $S | grep -E "дубль id|scope test|повторный|без регистрации|только дополняется|n_program"`
EXPECT: все «OK».
EVIDENCE: «OK дубль id отказ; OK scope test отказ; OK повторный результат отказ; OK результат без регистрации отказ; OK реестр только дополняется (префикс сохранён); OK n_program = 3 reg + n_prior». Боевой `docs/otchety/gl3v/REESTR.csv` содержит только шапку (тесты пишут в файл scratchpad).

## G7 — известные ответы DM/Холм/бутстрап/MCS/QLIKE/выравнивание/шаги на синтетике
CHECK: `PYTHONPATH=. python3 $S/known_answers.py $S | grep -E "FAIL|ИТОГ"`
EXPECT: одна строка «ИТОГ: ВСЕ ПРОЙДЕНО», строк FAIL нет (54 проверки «OK»).
EVIDENCE: «ИТОГ: ВСЕ ПРОЙДЕНО». Среди проверок: qlike(2,1) = 1 − ln 2; Холм [0,01; 0,04; 0,03] → [0,03; 0,06; 0,06] (m=3), [0,05; 0,12; 0,12] (m=5); t_simple[1..5] = 3/(√2,5/√5); NW лаг 1 = 3/√((2,5+5/3)/5); бутстрап константных потерь → rel = 50, ширина 0, блок max(h,10); MCS исключает худшую модель, равные остаются; align отказывает при другом ключе / факте / дубле / f ≤ 0 / NaN.

## G8 — панель: цели и окна совпадают с определением
CHECK: `PYTHONPATH=. python3 $S/known_answers.py $S | grep -E "y5|yc5|tp5|yc1|rv_w0|rv_d|234|17 бумаг|dev-значения"`
EXPECT: все «OK».
EVIDENCE: все 9 строк «OK» (y5 = rv.shift(−5) на SBER, последние 5 строк NaN; yc5 = среднее rv[t+1..t+5]; tp5 = date.shift(−5); rv_w0/rv_m0 кончаются днём t; rv_d = RV дня t−1; 234 признака; 17 бумаг; цели dev совпадают с full там, где t⁺ ≤ 2021).

## G9 — PIT-матрица features_pit_v3 подключена, цели те же
CHECK: `PYTHONPATH=. python3 $S/pit.py`
EXPECT: ключи те же; rv и цели равны диссертации; `feature_names('pit_v3')` содержит rv_pit.
EVIDENCE: «same keys/order: True; rv и цели совпадают с диссертацией: True; feature_names(pit_v3) в панели: True True True 234; признаков (кроме rv) с отличием diss vs pit_v3: 147».

## G10 — N прежних раундов главы 3 собран с источниками
CHECK: `PYTHONPATH=. python3 $S/known_answers.py $S | grep "n_prior"`
EXPECT: «n_prior = 36681»; таблица — `docs/otchety/gl3v/L0/N_PRIOR.csv` (13 строк, источники по каждой).
EVIDENCE: «n_prior = 36681 ; n_program(боевой, пустой) = 36681». Состав и оговорки — L0.md §4.

## G11 — размеры и компиляция
CHECK: `wc -l models_v2/gl3v/common/*.py && python3 -m py_compile models_v2/gl3v/__init__.py models_v2/gl3v/common/*.py`
EXPECT: каждый файл ≤ 500 строк; компиляция без ошибок.
EVIDENCE: check.py 125, data.py 108, evalq.py 101, reestr.py 80, stats.py 153, wf.py 35; compiled.

Закрыто 11 из 11 (v1.0). ABANDON: нет.

# v1.1 (протокол разд. 8а; 26.11.2026). Прежние G1–G11 перезапущены после правок — все зелёные (G18).

## G12 — режим diss: переобучение HAR-J (простой МНК через модуль) воспроизводит D1 до 4 знаков
CHECK: `python3 -W ignore -m models_v2.gl3v.common.check --diss-repro`
EXPECT: rc 0; D1 0,5241 / 0,7958 / 0,9608 (прогнозы не читаются из файлов; `wf.walk(mode='diss')`, `data.load('full', fill='median')`).
EVIDENCE: D1 = 0,524079 / 0,795810 / 0,960841; три «OK», ИТОГ: ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ. Без заполнения медианой (сырая матрица) даёт 0,5260 / 0,8082 / 0,9733 — заполнение обязательно для воспроизведения.

## G13 — purged не отдаёт в обучение пары с t⁺ >= 01.01.Y
CHECK: `python3 -W ignore -m models_v2.gl3v.common.check --wf-guard | grep -E "purged h=.* (t⁺ <|обучение =)"`
EXPECT: все «OK» для h = 1, 5, 22 и Y = 2017…2021: t⁺ < 01.01.Y и обучение = ровно все пары с t⁺ <= 31.12.(Y−1); плюс мутант в `leak_free`.
EVIDENCE: 30 строк «OK» (3 h × 5 лет × 2); «OK leak_free ловит обучение с t⁺ >= 01.01.2019 (мутант)»; «OK split: пара t=20.12.2018, t⁺=07.01.2019 не в обучении шага 2019».

## G14 — подшаги Q/M не видят пар с t⁺ после начала подшага; полнота и рост
CHECK: `python3 -W ignore -m models_v2.gl3v.common.check --wf-guard | grep -E "шагах Y/Q/M|подшагов|растёт"`
EXPECT: для h = 1, 5, 22: «во всех 85 шагах Y/Q/M обучение без пар с t⁺ >= начала теста»; тесты подшагов 2019 = тест года; обучение растёт по подшагам, первый = годовому.
EVIDENCE: 85 шагов (5 Y + 20 Q + 60 M) на h=1…22 — все «OK»; ИТОГ: ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ (всего 68 строк OK в `--wf-guard`, включая G15).

## G15 — режим diss в wf (год t < Y−1, val = Y−1, тест = Y, без очистки) и окно обучения
CHECK: `python3 -W ignore -m models_v2.gl3v.common.check --wf-guard | grep -E "diss|окно"`
EXPECT: «OK» для Y = 2018, 2020 и h = 1, 5, 22: обучение год t < Y−1, val = Y−1, тест = Y, обучение отличается от purged; окно 2 года — пары с t позже T_end−2 лет; diss + Q → ValueError.
EVIDENCE: все «OK» (см. вывод команды).

## G16 — заполнение медианой совпадает с подготовленными данными диссертации; fill только для diss
CHECK: `python3 -W ignore -m models_v2.gl3v.common.check --data-modes | grep -E "fill"`
EXPECT: заполненная панель dev = `data/prepared/{train,val,test,walkforward_2020,walkforward_2021}.parquet` по 234 признакам, макс. расхождение 0,0; значения = `medians.json`; rv и цели не меняются; fill при mix — ValueError.
EVIDENCE: train 15239 строк, val 4318, test 4284, wf2020 4250, wf2021 4335 — расхождение 0,0; 219 столбцов с пропусками = medians.json; «fill='median' только для diss (mix → ValueError)».

## G17 — mix и days_since
CHECK: `python3 -W ignore -m models_v2.gl3v.common.check --data-modes | grep -E "mix|days_since"`
EXPECT: 23 собственных = features_all побитно (с NaN), 211 внешних = features_pit_v3 побитно (с NaN, не заменены), rv, rv_d0/w0/m0 и цели = диссертации; days_since → +8 столбцов, без опции их нет; days_since при diss → ValueError.
EVIDENCE: все «OK»; внешние отличаются от diss в 142 из 211 (подмена идёт); «ИТОГ: ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ».

## G18 — реестр: единица N — пара (id, h); прежние гейты зелёные; размеры
CHECK: `PYTHONPATH=. python3 $S/known_answers.py $S | grep -E "FAIL|ИТОГ|пар|h вне"` и перезапуск CHECK G1–G5, G9, G11
EXPECT: «ИТОГ: ВСЕ ПРОЙДЕНО» (54 + 6 новых проверок реестра); G1…G11 как в EVIDENCE выше; `REESTR.csv` — одна шапка с столбцом h; n_prior = 36681.
EVIDENCE: известные ответы — ИТОГ ВСЕ ПРОЙДЕНО (новые: тот же id на другом h допускается, N = пары; дубль пары отказ; h вне 1/5/22 отказ; результат пары отдельно; результат на незарегистрированном h отказ). G1 «совпало 9 из 12», rc 0; G2 макс. 4,5e-7; G5 ИТОГ ПРОЙДЕНЫ; G9 «147»; G10 n_prior 36681. Размеры: check 135, check11 167, data 150, wf 81, reestr 92 (≤ 500); compiled.

Закрыто 18 из 18 (11 прежних + 7 новых). ABANDON: нет. Тесты pytest и мутации — за тестировщиком.

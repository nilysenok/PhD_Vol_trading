# GATES — лист Ц1 (данные, уровни, показатели), kodir, 06.12.2026

Контракт: `docs/plany/diap/C_KONTRAKT.md` v1; задание `zadaniya/C1_C2_C3_dvizhok.md`. Скрипты проверок лежат вне проекта, в папке сессии (`<сессия>` = `/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/bcbcbb6a-5908-40eb-b928-af0640c5550b/scratchpad`): `schet_c1.py`, `mut_c1.py` (копия `scripts/diap` и тестов Ц1 во временный каталог, подложенная ошибка, запуск теста), `proba_c1.py`, `ruchnoj_c1.py`.

## G1 — файлы владения есть, каждый ≤ 500 строк, функции ≤ 60 строк
CHECK: python3 <сессия>/schet_c1.py
EXPECT: 6 файлов, max строк ≤ 500, max длина функции ≤ 60
EVIDENCE: c_dannye.py 352 строки (функция до 29), c_urovni.py 98 (17), c_pokazateli.py 206 (19), test_c_dannye.py 430 (18), test_c_urovni.py 210 (15), test_c_pokazateli.py 274 (34); «файлов 6 max строк 430 max функция 34 OK»

## G2 — свои тесты зелёные
CHECK: python3 -m pytest tests/diap/test_c_dannye.py tests/diap/test_c_urovni.py tests/diap/test_c_pokazateli.py -q
EXPECT: 0 failed
EVIDENCE: 57 passed in 1.65s (код возврата 0); `python3 -m py_compile` трёх модулей — без ошибок

## G3 — каждая мутация «М:» Т1.1–Т1.12 подложена и тест упал
CHECK: python3 <сессия>/mut_c1.py
EXPECT: все строки «упал: да»; на неизменённой копии — 0 failed
EVIDENCE: «БАЗА (без мутации): 57 passed (код 0)»; 42 мутации, все «упал: да»; итог «ВСЕ МУТАЦИИ ЛОВЯТСЯ» (таблица — C1_OTCHET.md). В ходе работы две мутации (пик просадки с нуля, ключ кэша без хэша кода) прошли мимо тестов — добавлены тесты `test_t19_prosadka_pik_s_pervogo_dnya_okna`, `test_t112_kluch_zavisit_ot_koda_rezhima_tf_konca`, после чего упали

## G4 — прогон на настоящих данных разработки, H1 и M10, максимум даты ≤ 30.12.2021
CHECK: python3 <сессия>/proba_c1.py (zagruzit("razrabotka","H1") и ("razrabotka","M10"))
EXPECT: макс. vremya ≤ 2021-12-30 23:59; 17 бумаг; 291 751 строка H1, 1 681 743 строки M10 (числа контракта)
EVIDENCE: H1: бумаг 17, строк 291751, мин 2014-06-09 10:00, макс 2021-12-30 18:00, сетка 17180, дней 1909; M10: бумаг 17, строк 1681743, мин 2014-06-09 10:00, макс 2021-12-30 18:40, сетка 100913, дней 1909; кэш читается равным свежему счёту (ставка и бары)

## G5 — время загрузки (раздел 6 не задаёт цели на загрузку; замер)
CHECK: тот же прогон; отдельно `/usr/bin/time -l` одного процесса
EXPECT: числа записаны в C1_OTCHET.md
EVIDENCE: H1 холодный 0,56–0,61 с, из кэша 0,04–0,06 с; M10 холодный 2,19–2,42 с, из кэша 0,11–0,19 с; кэш H1 21,5 МБ, M10 100,5 МБ; пик памяти процесса M10: 1,58 ГБ холодный, 0,63 ГБ из кэша; H1: 0,38 / 0,19 ГБ

## G6 — Pivot, VWAP и остальные столбцы дня одной бумаги на настоящих данных равны ручному расчёту
CHECK: python3 <сессия>/ruchnoj_c1.py (чистый Python по сырым часовым барам SBER, без кода c_*)
EXPECT: расхождение ≤ 1e-9 (P, R1, S1, R2, S2, atr, obem_sr, tr_bum_50/100/200, vwap_den/ned/mes на каждом баре трёх дней)
EVIDENCE: дни 14.03.2019, 30.12.2021, 20.07.2016; «макс. расхождение с ручным расчётом: 2.84e-13»; пример 14.03.2019: P 205,266667, R1 206,733333, S1 204,533333, R2 207,466667, S2 203,066667, ATR 3,295, vwap_den последнего бара 204,473856

## G7 — период проверки на настоящих файлах не читался
CHECK: grep -n "read_table\|read_parquet\|ParquetFile\|open(" scripts/diap/c_dannye.py; прогоны G4/G6 — только `razrabotka`
EXPECT: каждое чтение баров, IMOEX, ряда ЦБ и msp идёт с фильтром даты до загрузки строк; `zagruzit("proverka")` на настоящих файлах не вызывался
EVIDENCE: чтения баров (H1 стр. 156, M10 стр. 164), IMOEX (179), ряда ЦБ (203), msp (235) — все с `filters=`; `zagruzit("proverka")` вызывался только в тестах на синтетических файлах в tmp_path (`puti=`); настоящих файлов с датами после 30.12.2021 тест не открывает

## G8 — `git status --short` показывает только файлы владения Ц1
CHECK: git status --short | grep -E "c_dannye|c_urovni|c_pokazateli|GATES_C1|C1_OTCHET"
EXPECT: только файлы Ц1
EVIDENCE: `?? docs/plany/diap/GATES_C1.md`, `?? scripts/diap/c_dannye.py`, `c_pokazateli.py`, `c_urovni.py`, `?? tests/diap/test_c_dannye.py`, `test_c_pokazateli.py`, `test_c_urovni.py` (+ C1_OTCHET.md); чужие `??` — файлы Ц0, Ц2а, Ц2б, Ц3 и `ZHURNAL.md` (изменён дирижёром); кэш в проект не писался (прогоны — в папке сессии)

## Реестр
закрыто 8 из 8; ABANDON: 0; pending: 0

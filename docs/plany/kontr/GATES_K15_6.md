# GATES — K15, круг 6: счёт круга 6 на разработке (F01–F08, ансамбль `ansambl`, `den = osnovnaya`), половины и отрезки, итог; 05.12.2026 (по `date`: 19:09–19:13 MSK)

Копия `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Задание: `docs/plany/kontr/zadaniya/K15_krug_N.md`, N = 6, префикс `F`, попытки 281–296. Правила — `PRAVILA_2.md` (дополнение 05.12 17:35: (г), (д)), движок — `DVIZHOK.md` (K14, K16, K17, K18), карточка — `KARTOCHKA_6.md` (не менять), толкования — `KRUG_6_opredeleniya.md` (Р73–Р83). Шаги этого исполнителя: счёт, половины и отрезки, итог, тесты. Коммит — дирижёр.

## G0 — JSON и толкования закоммичены дирижёром до счёта
CHECK: git log -1 --format='%h %cI' ce6e43ef7; git show --stat ce6e43ef7 | grep -E "F0[0-9].json|KARTOCHKA_6|KRUG_6_opredeleniya|krug6_karta"
EXPECT: коммит `ce6e43ef7` существует, содержит varianty/F01…F08.json, KARTOCHKA_6.json, KRUG_6_opredeleniya.md, tests/test_kontr_pr_krug6_karta.py; время коммита раньше первого файла KRUG_6.csv
EVIDENCE: ЗАКРЫТ (19:09): `ce6e43ef7 2026-12-05T19:08:40+03:00`; в `git show --stat`: KRUG_6_opredeleniya.md, F01…F08.json (8), KARTOCHKA_6.json, tests/test_kontr_pr_krug6_karta.py; первый запуск счёта — 19:09:38 (позже коммита).

## G1 — JSON равны карточке (тест круга 6)
CHECK: python3 -m pytest tests/test_kontr_pr_krug6_karta.py -q
EXPECT: passed, 0 failed
EVIDENCE: ЗАКРЫТ: `12 passed in 0.24s` (код 0, 19:09).

## G2 — KRUG_6.csv: 16 строк (8 вариантов × 2 исполнения), попытки 281…296 по порядку; второй прогон в другой каталог побайтно равен (три csv)
CHECK: python3 -m moex_volatility.kontr.pravila.krug --karta 6 --out docs/plany/kontr/pravila; тот же — в <scratchpad>/k15_6/prog2; cmp KRUG_6.csv, KRUG_6_gody.csv, KRUG_6_tikery.csv; проверка числа строк и попыток скриптом
EXPECT: 16 строк данных, попытки 281..296 без пропусков, по 2 строки на вариант; cmp без вывода (код 0)
EVIDENCE: ЗАКРЫТ (19:09–19:10): оба прогона код 0; `cmp` по трём csv — «ok» ×3 (побайтно равны); скрипт `k15_6/chk_g2.py`: `строк 16 попытки 281..296 по порядку: True строк на вариант: [2] варианты: F01…F08`; `wc -l`: KRUG_6.csv 17, KRUG_6_gody.csv 225, KRUG_6_tikery.csv 545 (с шапкой).

## G3 — KRUG_6_poloviny.csv и KRUG_6_itog.md
CHECK: скрипты в scratchpad (`k15_6/poloviny.py`, `k15_6/sobrat_itog.py`; движок — только чтение; числа не руками) → `KRUG_6_poloviny.csv` (Шарпы S1 и S2 на 27.03.2015–28.12.2018, 03.01.2019–30.12.2021, 2015–2016 и 2017–2021, оба исполнения; контроль: полный ряд = csv до 1e-6; даты ≥ 2022 отсутствуют — assert) и `KRUG_6_itog.md`
EXPECT: таблицы 8 вариантов × 2 исполнения; условие (а)+(б)+(г) списком по возрастанию меры (F07 справочный отдельно, F08 в списке как вариант другого семейства и отдельно); сравнение F03 с точками сетки (E01–E04, E07–E10); F07 − F03, F08 − F03; годы и 17 бумаг для выполнивших и трёх лучших по Шарпу; ожидание карточки по пунктам
EVIDENCE: ЗАКРЫТ (19:11–19:13): `poloviny.py`: `строк 160 контроль 1e-6 пройден для 32 рядов` (assert по датам < 2022-01-01 и по равенству полному ряду пройдены; в csv 161 строка с шапкой); `sobrat_itog.py`: `записано 270 строк; лучший F04 (б): ['F04'] (б)+(г): [] только б: ['F04'] топ3 Шарп: ['F04', 'F02', 'F03'] F07 (г): False`; в итоге есть таблицы 1–3, 5a/5b (сравнение с точками), разности с F03, условие ворот, ожидание по пунктам, годы и 17 бумаг (F04, F02, F03); файл просмотрен.

## G4 — тесты
CHECK: python3 -m pytest tests/test_kontr_pr_*.py -q
EXPECT: 0 failed
EVIDENCE: ЗАКРЫТ: `470 passed in 29.35s` (код 0, 19:13).

## G5 — существующие файлы не изменены
CHECK: git status --short
EXPECT: нет строк ` M`/`M ` по существующим файлам; только новые `??` из владения (и `moex_volatility/kontr/out/` вне git, как было)
EVIDENCE: ЗАКРЫТ (19:13): `?? docs/plany/kontr/GATES_K15_6.md`, `?? …/KRUG_6.csv`, `KRUG_6_gody.csv`, `KRUG_6_itog.md`, `KRUG_6_poloviny.csv`, `KRUG_6_tikery.csv`, `?? moex_volatility/kontr/out/` (как было); строк ` M`/`M ` нет.

## ABANDON
(нет)

## Реестр
закрыто 6 из 6 (G0–G5).

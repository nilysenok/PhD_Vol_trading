# GATES — K15, круг 5: счёт круга 5 на разработке (E01–E14, `den = osnovnaya`), половины, итог; 05.12.2026 (по `date`: 18:24–18:29 MSK)

Копия `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Задание: `docs/plany/kontr/zadaniya/K15_krug_N.md`, N = 5, префикс `E`, попытки 253–280. Правила — `PRAVILA_2.md` (дополнение 05.12 17:35: (г), (д)), движок — `DVIZHOK.md` (K14, K16, K17), карточка — `KARTOCHKA_5.md` (не менять), толкования — `KRUG_5_opredeleniya.md` (Р65–Р72). Шаги этого исполнителя: счёт, половины, итог, тесты. Коммит — дирижёр.

## G0 — JSON и толкования закоммичены дирижёром до счёта
CHECK: git log -1 --format='%h %cI' 00c39083b; git show --stat 00c39083b | grep -E "E[0-9]+.json|KARTOCHKA_5|KRUG_5_opredeleniya|krug5_karta"
EXPECT: коммит `00c39083b` существует, содержит varianty/E01…E14.json, KARTOCHKA_5.json, KRUG_5_opredeleniya.md, tests/test_kontr_pr_krug5_karta.py; время коммита раньше первого файла KRUG_5.csv
EVIDENCE: ЗАКРЫТ (05.12.2026 18:24): `00c39083b 2026-12-05T18:24:02+03:00`; в `git show --stat`: KRUG_5_opredeleniya.md, E01…E14.json (14), KARTOCHKA_5.json, tests/test_kontr_pr_krug5_karta.py; первый запуск счёта — 18:24:59 (позже коммита).

## G1 — JSON равны карточке (тест круга 5)
CHECK: python3 -m pytest tests/test_kontr_pr_krug5_karta.py -q
EXPECT: passed, 0 failed
EVIDENCE: ЗАКРЫТ: `18 passed in 0.19s` (код 0, 18:24).

## G2 — KRUG_5.csv: 28 строк (14 вариантов × 2 исполнения), попытки 253…280 по порядку; второй прогон в другой каталог побайтно равен (три csv)
CHECK: python3 -m moex_volatility.kontr.pravila.krug --karta 5 --out docs/plany/kontr/pravila; тот же — в <scratchpad>/k15_5/prog2; cmp KRUG_5.csv, KRUG_5_gody.csv, KRUG_5_tikery.csv; проверка числа строк и попыток скриптом
EXPECT: 28 строк данных, попытки 253..280 без пропусков, по 2 строки на вариант; cmp без вывода (код 0)
EVIDENCE: ЗАКРЫТ (18:24–18:25): оба прогона код 0; `cmp` по трём csv — «ok» (побайтно равны); скрипт: `строк 28 попытки 253..280 по порядку: True строк на вариант: [2] варианты: E01…E14`; `wc -l`: KRUG_5.csv 29, KRUG_5_gody.csv 393, KRUG_5_tikery.csv 953 (с шапкой).

## G3 — KRUG_5_poloviny.csv и KRUG_5_itog.md
CHECK: скрипты в scratchpad (`k15_5/poloviny.py`, `k15_5/sobrat_itog.py`; движок — только чтение; числа не руками) → `KRUG_5_poloviny.csv` (Шарпы S1 и S2 на 27.03.2015–28.12.2018 и 03.01.2019–30.12.2021, оба исполнения, 14 вариантов + исходный B29 для пары E14; контроль: полный ряд = csv до 1e-6; даты ≥ 2022 отсутствуют — assert) и `KRUG_5_itog.md`
EXPECT: таблицы 14 вариантов × 2 исполнения (шесть показателей; мера; планка; мало сделок; сделок; средняя сделка до/после комиссии); пары «E — исходный» (разность Шарпов; по KRUG_2/3/4.csv); условие (а)+(б)+(г) списком по возрастанию меры (E14 отдельно); годы и 17 бумаг для выполнивших и трёх лучших по Шарпу; ожидание карточки по пунктам
EVIDENCE: ЗАКРЫТ (18:27–18:28): `poloviny.py`: `строк 180 контроль 1e-6 пройден для 60 рядов` (assert по датам < 2022-01-01 и по равенству полному ряду пройдены; в csv 181 строка с шапкой); `sobrat_itog.py`: `записано 388 строк; лучший E01; (б): E01, E03, E11, E13, E02, E06; (б)+(г): E03, E11, E02, E06; только (б): E01, E13; E14 (в): False; топ3 Шарп: E02, E01, E06; топ3 мера: E01, E05, E09`; в итоге есть таблицы 1–3, пары 4a/4b, условие ворот, ожидание по пунктам, годы и 17 бумаг (E03, E11, E02, E06, E01, E05, E09 — годы; E03, E11, E02, E06, E01 — бумаги); файл перечитан.

## G4 — тесты
CHECK: python3 -m pytest tests/test_kontr_pr_*.py -q
EXPECT: 0 failed
EVIDENCE: ЗАКРЫТ: `427 passed in 29.22s` (код 0, 18:28; 409 прежних + 18 нового).

## G5 — существующие файлы не изменены
CHECK: git status --short
EXPECT: нет строк ` M`/`M ` по существующим файлам; только новые `??` из владения (и `moex_volatility/kontr/out/` вне git, как было)
EVIDENCE: ЗАКРЫТ (18:28): `?? docs/plany/kontr/GATES_K15_5.md`, `?? …/KRUG_5.csv`, `KRUG_5_gody.csv`, `KRUG_5_itog.md`, `KRUG_5_poloviny.csv`, `KRUG_5_tikery.csv`, `?? moex_volatility/kontr/out/` (как было); строк ` M`/`M ` нет.

## ABANDON
(нет)

## Реестр
закрыто 6 из 6 (G0–G5).

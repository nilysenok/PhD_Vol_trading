# GATES — K15, круг 4: толкования до счёта, карточки D01–D24 (JSON), счёт круга 4 на разработке, итог; шаги 1–2 исполнителя листа K15, 05.12.2026 (время по `date`: 17:35–17:38 MSK)

Копия `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Задание: `docs/plany/kontr/zadaniya/K15_krug_N.md`, N = 4, префикс `D`, `popytka_nachalo` 205 (попытки 205–252). Правила — `PRAVILA_2.md` (с дополнением 05.12 17:35: условия ворот (г), (д)), движок — `DVIZHOK.md` (с дополнениями K14, K16), карточка — `KARTOCHKA_4.md` (не менять). Гейты написаны до первой правки файлов листа; EVIDENCE — `pending` до выполнения.

Порядок (указание дирижёра): шаги 1–2 (толкования и JSON, тест-сверка) — этим исполнителем; коммит делает дирижёр; счёт (`krug --karta 4`, G2), итог (G3), общий прогон тестов (G4) и итоговая проверка (G5) — следующим исполнителем после коммита. Счёт в этом исполнении не запускался.

## G0 — коммит карточек до счёта
CHECK: python3 -m pytest tests/test_kontr_pr_krug4_karta.py -q (зелёный) → дирижёр коммитит (только varianty/D01…D24.json, varianty/KARTOCHKA_4.json, KRUG_4_opredeleniya.md, tests/test_kontr_pr_krug4_karta.py, GATES_K15_4.md); затем `git show --stat HEAD` и `git log -1 --format=%cI`; счёт (G2) запускается после коммита
EXPECT: в коммите только файлы листа; время коммита раньше первого файла KRUG_4.csv
EVIDENCE: pending (коммит — за дирижёром; исполнитель не коммитит). Контрольные суммы перед коммитом (sha256, первые 16): KARTOCHKA_4.json b6313f06c03b183d, KRUG_4_opredeleniya.md 155d6386d9c6f7bd, test_kontr_pr_krug4_karta.py 2183d6a3e5c439ed, KARTOCHKA_4.md 6d87a245c1edd66b.

## G1 — 24 JSON читаются загрузчиком и равны таблицам карточки и разделу «Общие» поле за полем; KARTOCHKA_4.json — D01…D24, popytka_nachalo 205
CHECK: python3 -m pytest tests/test_kontr_pr_krug4_karta.py -q
EXPECT: passed (сверка id/семейство/ТФ/стороны/окно/порог/тренд/выход/время/стоп/рынок/N сильнейших/режим волатильности/база/дивиденды/параметры по тексту таблиц; ссылки «C15 + …» раскрыты и сверены с `varianty/C15.json`; мутанты карточек пойманы; список — D01…D24, 205)
EVIDENCE: `28 passed in 0.19s` (код возврата 0, 05.12.2026 17:37): 24 карточки сверены с таблицей сетки (14 строк, исключены C13/C15/C21), таблицей «по одному изменению к C15» (D15–D24) и разделом «Общие» (числа читаются из текста); `variant.zagruzit` принимает все 24 (D20 — `srednyaya.tip = net` + `max_bar = 5`; D22 — `napravleniya = obe` + `trend.po_trendu 200`; D24 — `odni_na_vse`, 9 комбинаций); D15–D23 равны C15 с названным изменением (S1 и S2); 24 различных хэша, ни один не равен хэшу C13, C15, C21; список `{"karta": 4, "varianty": D01…D24, "popytka_nachalo": 205}`; 26 мутантов карточек пойманы. Полный прогон `python3 -m pytest tests/test_kontr_pr_*.py -q` — `395 passed in 26.34s` (367 прежних + 28 нового). Всё, что движок не умеет, — ничего: все 24 строки выражаются полями движка.

## G2 — KRUG_4.csv: 48 строк (24 вариантов × 2 исполнения), попытки 205…252 по порядку; второй прогон в другой каталог побайтно равен (три csv)
CHECK: python3 -m moex_volatility.kontr.pravila.krug --karta 4 --out docs/plany/kontr/pravila; python3 -m moex_volatility.kontr.pravila.krug --karta 4 --out <scratchpad>/k15_4/prog2; cmp по KRUG_4.csv, KRUG_4_gody.csv, KRUG_4_tikery.csv; проверка числа строк и попыток
EXPECT: 48 строк данных, попытки 205..252 без пропусков, по 2 строки на вариант; cmp без вывода (код 0)
EVIDENCE: pending (следующий исполнитель, после коммита G0)

## G3 — KRUG_4_itog.md и KRUG_4_poloviny.csv
CHECK: скрипт итога (файл в scratchpad исполнителя; числа не набираются руками) собирает `KRUG_4_itog.md` из `KRUG_4*.csv`, `KRUG_3.csv`; Шарпы половин (Р63 `KRUG_4_opredeleniya.md`) считаются отдельным скриптом, импортирующим движок только на чтение, в `KRUG_4_poloviny.csv`; затем перечитать файлы
EXPECT: таблицы 24 вариантов × 2 исполнения (Шарп, доходность, просадка, доля прибыльных, экспозиция, сделок в год; S1 и S2; мера; планка; мало сделок; сделок всего; средняя сделка до и после комиссии; период показателей); лучший по мере при основном исполнении среди не «мало сделок» и не справочных (D23 справочный); условие ворот по (а), (б), (г) — списки (б) и (б)+(г); Шарпы половин: 27.03.2015–28.12.2018 и 03.01.2019–30.12.2021 (D24 — 2017–2018 и 2019–2021), оба исполнения, контроль: полный ряд даёт цифру KRUG_4.csv до 1e-6, дат ≥ 2022 нет; разность D23 − C15; ожидание карточки по пунктам; Шарп по годам и 17 бумаг для трёх лучших
EVIDENCE: pending (следующий исполнитель)

## G4 — полный прогон тестов kontr_pr
CHECK: python3 -m pytest tests/test_kontr_pr_*.py -q
EXPECT: 0 failed (395 к концу шагов 1–2; новых тестов в шагах 3–5 нет)
EVIDENCE: pending на момент итога; до счёта — `395 passed in 26.34s` (05.12.2026 17:37, код 0)

## G5 — существующие файлы не изменены
CHECK: git status --short (в копии)
EXPECT: нет строк с ` M`/`M ` (изменённых существующих файлов); только новые `??` из владения (и `moex_volatility/kontr/out/` вне git, как было)
EVIDENCE: pending на момент итога; к 17:38 (до счёта) — `git status --short`: только `?? docs/plany/kontr/pravila/KRUG_4_opredeleniya.md`, `?? docs/plany/kontr/pravila/varianty/D01…D24.json`, `?? docs/plany/kontr/pravila/varianty/KARTOCHKA_4.json`, `?? tests/test_kontr_pr_krug4_karta.py`, `?? docs/plany/kontr/GATES_K15_4.md`, `?? moex_volatility/kontr/out/`; изменённых существующих файлов нет.

## ABANDON
(нет)

## Реестр
Шаги 1–2: закрыт G1 (1 из 6); G0 — за дирижёром (pending); G2–G5 — pending, следующий исполнитель. ABANDON: 0.

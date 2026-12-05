# GATES — K15, круг 2: толкования до счёта, карточки B01–B42 (JSON), счёт круга 2 на разработке, итог; исполнитель листа K15, 05.12.2026 (время по `date`)

Копия `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Задание: `docs/plany/kontr/zadaniya/K15_krug_N.md`, N = 2, префикс `B`, `popytka_nachalo` 69 (попытки 69–152). Правила — `PRAVILA_2.md`, движок — `DVIZHOK.md` (с дополнением K14), карточка — `KARTOCHKA_2.md` (не менять). Гейты написаны до первой правки; EVIDENCE заполнено после выполнения (05.12.2026, ~16:25 MSK).

## G1 — 42 JSON читаются загрузчиком и равны строкам таблиц карточки и её разделу «Общие» поле за полем; KARTOCHKA_2.json — B01…B42, popytka_nachalo 69
CHECK: python3 -m pytest tests/test_kontr_pr_krug2_karta.py -q
EXPECT: passed (сверка id/семейство/ТФ/стороны/окно/порог/тренд/выход/время/объём/рынок/отбор/сетка/прибыльность по тексту таблицы; мутанты карточек пойманы; список — B01…B42, 69)
EVIDENCE: `46 passed in 0.24s` (код возврата 0): 42 карточки (`variant.zagruzit` принимает все), таблицы 24+18 строк и раздел «Общие», решётка B01–B24 = 2 окна × 3 порога × 2 тренда × 2 выхода, точечные проверки B25–B42, список `{"karta": 2, "varianty": B01…B42, "popytka_nachalo": 69}`, мутанты (подмена max_bar, стороны, ТФ, окна тренда, доли объёма, доли пути, n_sil, сетки, режима параметров, окна прибыльности, удаление блоков) пойманы. В ходе отладки теста первые запуски падали на ошибках самого теста (регулярка числа с запятой, сортировка с None) — исправлены в тесте; JSON и карточка при этом не менялись.

## G2 — KRUG_2.csv: 84 строки (42 варианта × 2 исполнения), попытки 69…152 по порядку; второй прогон в другой каталог побайтно равен (три csv)
CHECK: python3 -m moex_volatility.kontr.pravila.krug --karta 2 --out docs/plany/kontr/pravila; python3 -m moex_volatility.kontr.pravila.krug --karta 2 --out <scratchpad>/k15_2/prog2; cmp по KRUG_2.csv, KRUG_2_gody.csv, KRUG_2_tikery.csv; проверка числа строк и попыток
EXPECT: 84 строки данных, попытки 69..152 без пропусков, по 2 строки на вариант; cmp без вывода (код 0)
EVIDENCE: `wc -l KRUG_2.csv` = 85 (заголовок + 84), `list(popytka) == list(range(69, 153))` → True; оба прогона rc=0 (по ~8 с); `cmp` для KRUG_2.csv, KRUG_2_gody.csv, KRUG_2_tikery.csv — identical (код 0). sha256: KRUG_2.csv 4dfc9152da2a3802…, KRUG_2_gody.csv af4ff24d13b8eddd…, KRUG_2_tikery.csv fcb77740aea8c9cd…. Счёт — только разработка (27.03.2015–30.12.2021; B39–B42 — 2017–2021), ворота не читались.

## G3 — KRUG_2_itog.md: таблица 42 вариантов при двух исполнениях, мера, планка, мало сделок, сделки, лучший, условие ворот, ожидание по пунктам, Шарп по годам и 17 бумаг для трёх лучших
CHECK: python3 <scratchpad>/k15_2/sobrat_itog.py (генерирует файл из KRUG_2*.csv; числа не набираются руками); затем перечитать файл
EXPECT: файл есть, 42 варианта × 2 исполнения в таблицах 1 и 2, все разделы задания
EVIDENCE: `записано 385 строк; лучший B35 топ3 ['B35', 'B04', 'B06'] условие: []`; в файле разделы: счётчики, цель, таблицы 1–2 (84 строки каждая), лучший, условие ворот (42 строки; выполнивших — нет), ожидание по 5 пунктам, Шарп по годам и 17 бумаг для B35, B04, B06, оговорки.

## G4 — полный прогон тестов kontr_pr
CHECK: python3 -m pytest tests/test_kontr_pr_*.py -q
EXPECT: 0 failed (236 до правок + новые)
EVIDENCE: `282 passed in 26.18s` (236 прежних + 46 новых в test_kontr_pr_krug2_karta.py).

## G5 — существующие файлы не изменены
CHECK: git status --short (в копии)
EXPECT: нет строк с ` M`/`M ` (изменённых существующих файлов); только новые `??` из владения: `varianty/B*.json`, `varianty/KARTOCHKA_2.json`, `KRUG_2*`, `tests/test_kontr_pr_krug2_karta.py`, `GATES_K15_2.md` (+ `out/` вне git, как было)
EVIDENCE: `git status --short` — только `??`: GATES_K15_2.md, KRUG_2.csv, KRUG_2_gody.csv, KRUG_2_itog.md, KRUG_2_opredeleniya.md, KRUG_2_tikery.csv, varianty/B01.json…B42.json, varianty/KARTOCHKA_2.json, tests/test_kontr_pr_krug2_karta.py, moex_volatility/kontr/out/ (как было). Строк ` M`/`M ` нет; `KARTOCHKA_2.md`, движок и существующие тесты не менялись; `.claude/`, основная копия, `gl3-v`, каталог ворот не трогались.

## ABANDON
(нет)

## Реестр
закрыто 5 из 5; ABANDON: 0; pending: 0

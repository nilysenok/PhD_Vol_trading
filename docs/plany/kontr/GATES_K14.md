# GATES — K14: два исправления движка до счёта, карточки вариантов круга 1 (JSON), счёт круга 1 на разработке; исполнитель листа K14, 05.12.2026 (время по `date`)

Копия `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Задание: `docs/plany/kontr/zadaniya/K14_krug1.md`. Правила — `PRAVILA_2.md`, движок — `DVIZHOK.md`, карточка — `KARTOCHKA_1.md` (не менять). Гейты написаны до первой правки; EVIDENCE заполнено после выполнения (05.12.2026, ~16:20 MSK).

## G1 — T2 исправлено: дневной бар виден барам входа только с первого бара следующего торгового дня; мутант пойман; 1h/4h видны только после закрытия
CHECK: python3 -m pytest tests/test_kontr_pr_k14.py -q -k "t2 or starshie"
EXPECT: все выбранные тесты passed (порча дневного бара D не меняет решений на барах дня D при osnovnaya и vse; мутант «виден с последнего основного бара дня D» ловится; 1h/4h видны после закрытия)
EVIDENCE: `15 passed, 3 deselected in 6.13s` (код возврата 0). Внутри: 10 параметризованных тестов порчи дня D (5 конфигураций × osnovnaya/vse), тест на известном ответе `izvestnyj_den`, мутант T2 пойман (4 конфигурации), 1h/4h после закрытия и их мутант пойман. Старый тест `test_tf_signala_starshij_vidno_posle_zakrytiya` обновлён под новое правило (утверждал отменённое T2).

## G2 — IRAO: бары раньше 2015-01-20 не входят в расчёт кругов и ворот (одно место), якорь зелёный
CHECK: python3 -m pytest tests/test_kontr_pr_k14.py tests/test_kontr_pr_yakor.py -q -k "irao or yakor"
EXPECT: passed; якорь (синтетика и разработка) зелёный на прежних данных
EVIDENCE: `6 passed, 15 deselected in 2.15s` (3 теста IRAO, включая мутанты и путь ворот; 3 теста якоря, `test_yakor_razrabotka` на данных разработки без пропуска). Файлы якоря не менялись. Реальный источник круга: IRAO 1d с 2015-01-20 (1755 баров), 1h и 10m с 2015-01-20 10:00; AFLT с 2014-06-09 / 2014-06-02 (`scratchpad/k14/proverka_irao.py`).

## G3 — 34 JSON читаются загрузчиком и равны таблице карточки поле за полем; KARTOCHKA_1.json — A01…A34, popytka_nachalo 1
CHECK: python3 -m pytest tests/test_kontr_pr_k14_karta.py -q
EXPECT: passed (сверка id/семейство/ТФ/стороны/изменения строк таблицы и раздела «Общие», разворот ссылок «A03 + …», остальные поля — умолчания общих правил)
EVIDENCE: `37 passed in 0.18s` (34 карточки + таблица/«Общие» + список + мутанты карточек пойманы). Толкования — `docs/plany/kontr/pravila/KRUG_1_opredeleniya.md` (записаны до счёта).

## G4 — KRUG_1.csv: 68 строк, попытки 1–68; второй прогон в другой каталог побайтно равен
CHECK: python3 -m moex_volatility.kontr.pravila.krug --karta 1 --out docs/plany/kontr/pravila; python3 -m moex_volatility.kontr.pravila.krug --karta 1 --out <scratchpad>/k14/prog2; cmp по трём файлам KRUG_1*.csv; проверка числа строк и попыток
EXPECT: 68 строк данных, попытки 1..68 без пропусков; cmp без вывода (код 0)
EVIDENCE: `wc -l KRUG_1.csv` = 69 (заголовок + 68), `popytka == 1..68` → True; `cmp` для KRUG_1.csv, KRUG_1_gody.csv, KRUG_1_tikery.csv — «identical» (код 0). sha256 KRUG_1.csv fa59bf942e92…, KRUG_1_gody.csv d9f276b508b6…, KRUG_1_tikery.csv cf483000a873…. Счёт — только разработка (27.03.2015–30.12.2021), ворота не читались.

## G5 — KRUG_1_itog.md: таблица 34 вариантов, лучший, условие ворот, ожидание, Шарп по годам и 17 бумаг для трёх лучших
CHECK: python3 <scratchpad>/k14/sobrat_itog.py (генерирует файл из KRUG_1*.csv; числа не набираются руками); затем перечитать файл
EXPECT: файл есть, 34 варианта × исполнение, все разделы задания
EVIDENCE: `записано 328 строк; лучший A12 топ3 ['A12', 'A22', 'A07']`; в файле разделы: счётчики, цель, таблицы 1–2 (68 строк каждая), лучший, условие ворот (34 строки), ожидание, Шарп по годам и 17 бумаг для A12, A22, A07, оговорки.

## G6 — полный прогон тестов kontr_pr
CHECK: python3 -m pytest tests/test_kontr_pr_*.py -q
EXPECT: 0 failed (181 до правок + новые)
EVIDENCE: `236 passed in 34.79s` (181 прежних + 55 новых: 18 в test_kontr_pr_k14.py, 37 в test_kontr_pr_k14_karta.py; в test_kontr_pr_signaly.py изменён один тест — ожидание T2).

## G7 — изменены только файлы из владения
CHECK: git status --short
EXPECT: только `moex_volatility/kontr/pravila/*.py`, `tests/test_kontr_pr_*.py`, `docs/plany/kontr/pravila/{DVIZHOK.md, varianty/*, KRUG_1*}`, `docs/plany/kontr/GATES_K14.md` (+ `out/` вне git, как было)
EVIDENCE: изменены: DVIZHOK.md (только дополнение в конце), dannye_tf.py, indikatory.py, krug.py, signaly.py, vorota.py, tests/test_kontr_pr_signaly.py; новые: GATES_K14.md, KRUG_1.csv, KRUG_1_gody.csv, KRUG_1_tikery.csv, KRUG_1_itog.md, KRUG_1_opredeleniya.md, varianty/ (34 + KARTOCHKA_1.json), tests/test_kontr_pr_k14.py, tests/test_kontr_pr_k14_karta.py; `out/` — как было. KARTOCHKA_1.md не менялась (git diff пуст). `.claude/`, основная копия, `gl3-v` не трогались; `out/pravila/vorota/` не читался.

## ABANDON
(нет)

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0

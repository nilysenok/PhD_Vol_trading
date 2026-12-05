# GATES — K12, данные по таймфреймам, замок ворот, ставка 2015–2021 (05.12.2026)

Копия: `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Задание: `zadaniya/K12_dannye_tf.md`. Владение: `moex_volatility/kontr/pravila/{__init__,dannye_tf,sborka_dannyh,stavka_razrabotka}.py`, `tests/test_kontr_pr_dannye_*.py`, `docs/plany/kontr/pravila/DANNYE.md`, этот файл; выход сборки — `moex_volatility/kontr/out/pravila/`. Существующие файлы не правятся. Данные >= 2026-03-02 не читаются; на датах >= 2022-01-01 — только целостность.

## G1 — восемь файлов разработки и восемь ворот, границы дат
CHECK: `python3 -m moex_volatility.kontr.pravila.sborka_dannyh --proverit` (читается только столбец datetime: число строк, первая и последняя дата; хэши против SHA256SUMS.txt)
EXPECT: 16 файлов из 16 на месте; у каждого файла разработки последняя дата <= 2021-12-30, у каждого файла ворот <= 2026-02-03; SHA256SUMS совпадает с файлами
EVIDENCE: 05.12 15:33, код возврата 0: «файлов 16 из 16; итог: OK»; все 8 файлов разработки — последняя 2021-12-30 (строк: bars_10m 1896587, 1h 322354, 4h 109331, 1d 32426; indeks_10m 102873, 1h 17224, 4h 5742, 1d 1914); все 8 файлов ворот — последняя 2026-02-03 (3392297, 578691, 198030, 50906; 158080, 26377, 8792, 2934); «граница да; хэш да» у всех 16. Сборка (09 с): день из 10 минут против дневного файла — разработка: 32426 дней, 0 расхождений > 1e-9, 80 дней только в 10-минутках (до 2014-06-09); ворота: 18480 дней, 0 расхождений, 0 одиночных; баров вне 06:50–23:40: 0. ЗАКРЫТ.

## G2 — сверки в DANNYE.md с числами
CHECK: `python3 -m moex_volatility.kontr.pravila.sborka_dannyh --sverki` (только разработка) и `grep -c . docs/plany/kontr/pravila/DANNYE.md`; числа DANNYE.md совпадают с выводом команды
EXPECT: в DANNYE.md есть: источник 10 минут и покрытие по 17 бумагам; границы сессий; число баров в день по годам и сессиям; доля дней с расхождением > 0,1 % по бумагам (день и час); пропуски и нулевой объём; сплиты/дивиденды; константы длиннее одного бара
EVIDENCE: команда выполнена 05.12 15:33 (код 0), 7 разделов; DANNYE.md — 157 непустых строк; разделы файла: 2 (источник, покрытие 17+IMOEX: первая дата, 1709 дней разработки у каждой), 3 (сессии, сетка, бары/день по годам), 4 (день: 0,0 % по всем сессиям; 16–19 % close при только основной), 5 (час: 0 расхождений без бара 09:50, 291751 бар по 17 бумагам), 6 (пропуски 0, нулевой объём 0, IMOEX объём 0), 7 (IRAO 2015-01-20 ×107 — сплит не скорректирован; VTBR ×5000 за всю историю), 8 (константы). Числа таблиц переписаны из вывода команды. ЗАКРЫТ.

## G3 — замок ворот (тесты)
CHECK: `python3 -m pytest tests/test_kontr_pr_dannye_vorota.py -q`
EXPECT: без токена, с чужим токеном и после повторной выдачи отказ; реестр пишется до выдачи; отказ без карточки в git, без вердикта, по уже открытому варианту; проверка границы падает на подложенном файле; мутант «замок отключён» пойман
EVIDENCE: 05.12 15:31: `16 passed in 2.57s` (временные каталоги, поддельный реестр, `git init` во временном каталоге; настоящие KATALOG, REESTR, DOC_PRAVILA подменены на несуществующие; настоящий `VOROTA_REESTR.csv` не создавался). ЗАКРЫТ.

## G4 — ставка 2015–2021 и равенство на 2022+
CHECK: `python3 -m pytest tests/test_kontr_pr_dannye_stavka.py -q`
EXPECT: `stavka(daty)` покрывает 2015-03-27 … 2026-02-03; на датах 2022-01-03 … 2025-12-30 побитно равна `sverka.stavka_iz_csv()`; источник ряда 2015–2021 описан в DANNYE.md
EVIDENCE: 05.12 15:33: `6 passed in 1.18s` (включая мутант «ряд потолок искажён на 1e-9» — пойман; `np.array_equal` по rf_cd и kr_ann на 1062 датах 2022–2025; ступени ставки 14 %, 11 %, 10,5 %, 7,75 %, 8,5 % на их датах). Источник — DANNYE.md, раздел 9. ЗАКРЫТ.

## G5 — pytest зелёный
CHECK: `python3 -m pytest tests/test_kontr_pr_dannye_*.py -q`
EXPECT: все тесты проходят, мутант «бар старшего таймфрейма включает 10-минутку следующего бара» пойман, сборка 1 ч и 4 ч на синтетике совпадает с известным ответом
EVIDENCE: 05.12 15:36 (после последней правки кода): `33 passed in 3.88s`; в том числе `test_sborka_1h_4h_izvestnyj_otvet`, `test_myutant_bar_vklyuchaet_sleduyushchuyu_desyatiminutku_pojman`, `test_myutant_chtenie_bez_obrezki_granicy_lovitsya`, `test_myutant_zamok_bez_proverki_tokena_lovitsya`, `test_myutant_ravenstvo_2022_lovitsya`. ЗАКРЫТ.

## G6 — существующие файлы не изменены
CHECK: `git status --short | grep -v '^??' | wc -l` и `git status --short | grep '^??'`
EXPECT: 0 изменённых отслеживаемых файлов; из неотслеживаемых мои — только перечисленные в «Владение» (плюс `out/`, не мои)
EVIDENCE: 05.12 15:34: первая команда — `0`; вторая — мои: `docs/plany/kontr/GATES_K12.md`, `docs/plany/kontr/pravila/DANNYE.md`, `tests/test_kontr_pr_dannye_{stavka,tf,vorota}.py`, в `moex_volatility/kontr/pravila/` — `__init__.py`, `dannye_tf.py`, `sborka_dannyh.py`, `stavka_razrabotka.py` (остальное в каталоге и `GATES_K13.md`, `tests/kontr_pr_sint.py`, `test_kontr_pr_{avtomat,variant,yakor}.py` — K13); `moex_volatility/kontr/out/` не в `.gitignore` (в git не добавлять). ЗАКРЫТ.

Реестр: закрыто 6 из 6.

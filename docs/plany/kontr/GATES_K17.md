# GATES K17 — поле `den` (дневной бар по основной сессии) и карточки круга 5 в JSON (без счёта)

Задание: `docs/plany/kontr/zadaniya/K17_den_osnovnaya.md`. Копия `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Не коммитить.
Отступление: файл гейтов записан после первых правок кода (`dannye_tf.den_osnovnoj`, `signaly`, `variant`, `pokazateli_schet`), а не до них; гейты и ожидания ниже составлены до написания тестов и до регресса. `EVIDENCE` — вывод команд от 05.12.2026.

## G1 — поле `den`, известный ответ
CHECK: `python3 -m pytest tests/test_kontr_pr_k17_den.py -q`
EXPECT: зелёные: дневной бар `osnovnaya` на синтетике с утром и вечером: open = открытие первого основного бара, high/low — по основным, close = закрытие последнего основного бара (18:50), volume — сумма основных; порча вечерних и утренних 10-минуток дня D не меняет ни бара дня D, ни сигнала дня D, ни цены исполнения; день без основной сессии — бара нет; `den = fajl` по умолчанию, хэш варианта не меняется, при `osnovnaya` меняется; неверное значение — ошибка загрузки; дивиденды при `den = osnovnaya` работают (день отсечки тот же); сценарий ворот считает вариант с `den = osnovnaya` на синтетике во временном каталоге.
EVIDENCE: `14 passed in 3.25s` (в файле 14 тестов: ручной ответ, сборка на синтетике, порча утра и вечера по трём наборам правил, контроль значимости порчи, умолчание и отсутствие чтения дневного файла, 2 мутанта, загрузка и ошибки, хэш, хэши 126 карточек кругов 1–4, дивиденды, расчёт варианта целиком, ворота, сверка на разработке)

## G2 — два мутанта пойманы
CHECK: `python3 -m pytest tests/test_kontr_pr_k17_den.py -q -k mutant`
EXPECT: зелёные: мутант «close дневного бара — последний бар дня, включая вечер» и мутант «индекс собран по всем сессиям, бумага — по основной» ловятся (на правке проверка даёт пустой список расхождений, на мутанте — непустой); сверка на разработке для 3 бумаг (и индекса): дневной close `osnovnaya` равен закрытию последнего 10-минутного бара основной сессии каждого дня.
EVIDENCE: `python3 -m pytest tests/test_kontr_pr_k17_den.py -q -k mutant` — `2 passed, 12 deselected in 1.06s` (на мутанте 1 расхождения у всех трёх бумаг и индекса, на мутанте 2 — только у индекса, обе проверки неизменности при порче вечера падают); сверка на разработке (SBER, LKOH, MTLR, IMOEX) — тест `test_razrabotka_close_osnovnoj_ravno_zakrytiyu_poslednego_bara_osnovnoj_sessii` в 14 passed (не пропущен).

## G3 — регресс кругов 1–4 побайтно
CHECK: `python3 -m moex_volatility.kontr.pravila.krug --karta N --out <tmp>/kN` для N = 1..4, затем `cmp <tmp>/kN/KRUG_N{,_gody,_tikery}.csv docs/plany/kontr/pravila/KRUG_N{,_gody,_tikery}.csv` (12 пар)
EXPECT: `cmp` молчит по всем 12 парам.
EVIDENCE: скрипт `regress.sh` (scratchpad `k17/`), повтор на итоговом коде после удаления прежних выходных файлов: `krug 1…4 exit 0`; `cmp` по KRUG_{1,2,3,4}.csv, _gody.csv, _tikery.csv — без вывода (12 из 12 «identichen»). Выходные файлы — в scratchpad, не в репозитории.

## G4 — 14 JSON = исходные + `den`
CHECK: `python3 -m pytest tests/test_kontr_pr_krug5_karta.py -q`
EXPECT: зелёные: `varianty/E01.json … E14.json` и `KARTOCHKA_5.json` (`popytka_nachalo` 253); каждый E-файл равен исходному из столбца «исходный» карточки 5 во всех полях, кроме `den`, `id`, `opisanie`, `semejstvo`, `ogovorka`; `den = osnovnaya` у всех; семейства `1d_otn_sinhr` (E01–E13) и `1d_korotko_sinhr` (E14); мутанты сверки пойманы.
EVIDENCE: `18 passed in 0.19s` (таблица 14 строк и семейства из текста карточки; по тесту на каждый E-файл: равенство исходному + `den`, загрузка, хэш отличается от исходного; точечные проверки; список `KARTOCHKA_5.json`; мутанты сверки пойманы).

## G5 — тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q`
EXPECT: 395 прежних + новые, без падений.
EVIDENCE: `427 passed in 29.58s` (395 прежних + 14 в `test_kontr_pr_k17_den.py` + 18 в `test_kontr_pr_krug5_karta.py`).

## G6 — владение файлами, счёт круга 5 не запускался
CHECK: `git status --short`
EXPECT: изменены/добавлены только: `moex_volatility/kontr/pravila/{dannye_tf,signaly,variant,pokazateli_schet}.py`, раздел «Дополнение K17» в `DVIZHOK.md`, `varianty/E01.json … E14.json`, `varianty/KARTOCHKA_5.json`, `KRUG_5_opredeleniya.md`, `tests/test_kontr_pr_k17_den.py`, `tests/test_kontr_pr_krug5_karta.py`, `GATES_K17.md` (+ прежнее `?? moex_volatility/kontr/out/`); `KRUG_*.csv`, прежние карточки, `KARTOCHKA_5.md`, `VOROTA_*` и каталог ворот не тронуты; команда `krug --karta 5` не запускалась (в истории команд её нет).
EVIDENCE: `git status --short`: изменены `DVIZHOK.md` (только раздел «Дополнение K17» в конце), `pravila/{dannye_tf,pokazateli_schet,signaly,variant}.py`; добавлены `GATES_K17.md`, `KRUG_5_opredeleniya.md`, `varianty/E01.json … E14.json` (14), `varianty/KARTOCHKA_5.json`, `tests/test_kontr_pr_k17_den.py`, `tests/test_kontr_pr_krug5_karta.py`; прежнее `?? moex_volatility/kontr/out/`. `KRUG_*.csv`, прежние карточки, `KARTOCHKA_5.md`, `VOROTA_*` не тронуты. В сессии запускались только `krug --karta 1|2|3|4` (регресс) и `krug --karta 9` на трёх пробных вариантах вне списка E (PROB1–PROB3 = D01+den, D01+den+dividendy, A31+den; временный каталог, разработка; числа нигде не записаны); `krug --karta 5`, сценарий ворот на настоящих данных и каталог ворот не использовались. Файлы кода ≤ 500 строк (наибольший `variant.py` — 449).

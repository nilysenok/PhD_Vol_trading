# GATES K16 — три дополнения движка правил (`vhod.baza`, `dop.rezhim_vol_min`, `dividendy`)

Задание: `docs/plany/kontr/zadaniya/K16_dopolnenie_dvizhka.md`. Копия `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Не коммитить.
Гейты записаны до первой правки (05.12.2026); при закрытии в CHECK уточнены имена файлов тестов (`test_kontr_pr_k16_baza.py`, `test_kontr_pr_k16_div.py`). `EVIDENCE` — вывод команд от 05.12.2026.

## G1 — `vhod.baza`
CHECK: `python3 -m pytest tests/test_kontr_pr_k16_baza.py -q -k baza`
EXPECT: все тесты зелёные: известный ответ x = ln C бумаги − ln C индекса (z = −1,7889 / −1,0954, длинная при отставании, короткая при опережении, полоса S2 с границей, выход «к средней» по x); нет бара индекса — сигнала нет и выход не срабатывает; порча будущих баров индекса не меняет решений (1d/1h, 1d/10m, 4h/10m, 1h/10m); мутант «индекс дня D виден внутри дня D» пойман; значение по умолчанию `cena` не меняет хэш варианта.
EVIDENCE: `13 passed in 0.97s` (в файле 13 тестов, имя файла содержит «baza»)

## G2 — `dop.rezhim_vol_min`
CHECK: `python3 -m pytest tests/test_kontr_pr_k16_baza.py -q -k vol_min`
EXPECT: зелёные: ATR14/SMA₅₀(ATR14) строго больше значения (граница vr = 1,0 не включается), нет SMA₅₀ — вход закрыт, совместно с `rezhim_vol_max`, на случайном ряде min и max разбивают сигналы; значение ≤ 0 и строка — ошибка загрузки.
EVIDENCE: `3 passed, 10 deselected in 0.68s`

## G3 — дивиденды: источник описан, файл, сверка 10 выплат
CHECK: `test -s moex_volatility/kontr/pravila/dividendy.csv && wc -l docs/plany/kontr/pravila/DIVIDENDY.md && python3 -m pytest tests/test_kontr_pr_k16_div.py -q -k "not chestnost and not mutant"`
EXPECT: файл есть; `DIVIDENDY.md`: путь, sha256, способ проверки по Д8, покрытие по бумагам и годам, число выплат 2015–2021, сверка 10 выплат (п. 5), риски (п. 6); тесты: известные ответы начисления (длинная +, короткая −, не удерживалась — нет), скорректированные цены, стопы и индикаторы в скорректированных ценах, быстрый автомат равен медленному (220 случайных сценариев), в файле нет дат ≥ 2026-03-02, граница разработки 2021-12-30 / ворот 2026-02-03, сверка отсечки на барах разработки, расчёт варианта с таблицей и без.
EVIDENCE: `86 docs/plany/kontr/pravila/DIVIDENDY.md`; `38 passed, 4 deselected in 1.35s`; сверка 10 выплат — `DIVIDENDY.md`, п. 5: у всех десяти открытие ниже закрытия предыдущего бара, доля падения/дивиденд 0,30–1,00; по 171 выплате медиана 0,83.

## G4 — честность и три мутанта
CHECK: `python3 -m pytest tests/test_kontr_pr_k16_baza.py tests/test_kontr_pr_k16_div.py -q -k "chestnost or mutant"`
EXPECT: зелёные: решения до даты t не зависят от выплат после t (сигнал, выход, z, сила, ATR/цена, позиции и сделки до t); порча будущих баров индекса не меняет решений; мутанты «индекс дня D виден внутри дня D», «дивиденд начислен короткой позиции с плюсом» (быстрый и медленный автомат), «скорректированные цены используют выплату на день раньше отсечки» пойманы (на правке проверка проходит, на мутанте — нет).
EVIDENCE: `9 passed, 46 deselected in 2.19s`

## G5 — регресс кругов 1 и 2 побайтно
CHECK: `python3 -m moex_volatility.kontr.pravila.krug --karta 1 --out <tmp1>`; `... --karta 2 --out <tmp2>`; `cmp <tmp>/KRUG_N{,_gody,_tikery}.csv docs/plany/kontr/pravila/KRUG_N{,_gody,_tikery}.csv`
EXPECT: `cmp` молчит по всем шести парам (хэш варианта `hesh_varianta` не учитывает поля K16 по умолчанию).
EVIDENCE: на итоговом коде `cmp` по KRUG_1.csv, KRUG_1_gody.csv, KRUG_1_tikery.csv, KRUG_2.csv, KRUG_2_gody.csv, KRUG_2_tikery.csv — без вывода (идентичны, каждая пара). Файлы расчёта — в scratchpad, не в репозитории.

## G6 — весь набор тестов
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q`
EXPECT: 282 прежних + 55 новых = 337, без падений.
EVIDENCE: `337 passed in 28.79s`

## G7 — владение файлами
CHECK: `git status --short` (до начала K16 были: `?? docs/plany/kontr/zadaniya/V10_krug2_pravila.md`, `?? moex_volatility/kontr/out/`; во время работы появился чужой `?? docs/plany/kontr/pravila/VERIFY_KRUG_2.md` — от проверяющего круга 2, не K16)
EXPECT: изменены/добавлены только: `moex_volatility/kontr/pravila/*.py` и `dividendy.csv`, `tests/test_kontr_pr_k16_*.py` (новые файлы; прежние тесты не менялись), раздел «Дополнение K16» в `DVIZHOK.md`, `DIVIDENDY.md`, `GATES_K16.md`; таблицы и карточки кругов не тронуты.
EVIDENCE: изменены `DVIZHOK.md` (только раздел K16 в конце), `pravila/{avtomat,avtomat_medl,krug,pokazateli_schet,signaly,variant,vorota}.py`; добавлены `GATES_K16.md`, `DIVIDENDY.md`, `pravila/{dividendy.py,dividendy.csv,sborka_dividendov.py}`, `tests/test_kontr_pr_k16_baza.py`, `tests/test_kontr_pr_k16_div.py`. `KRUG_*.csv`, `KARTOCHKA_*`, `varianty/` не тронуты.

## Закрыто 7 из 7

## Ограничения исполнения (не гейты)
Не читать `moex_volatility/kontr/out/pravila/vorota/`; не запускать сценарий ворот; на ценах с датой ≥ 2022-01-01 ничего не считать; данные ≥ 2026-03-02 не читать; процессов ≤ 2. Соблюдено: каталог ворот не читался, сценарий ворот не запускался; на барах разработки (≤ 2021-12-30) считались только сверки отсечек дивидендов и покрытие индексом; в таблицу дивидендов 2022–2026-02 (строки реестров, не цены) попали годные выплаты основного проекта.

# GATES K57 — движок круга 40: `ves.po_sigme`, `razryv_otkr.otbor_po_itogu`, `razryv_otkr.pauza_bumagi` (08.12.2026)

Задание: `docs/plany/kontr/zadaniya/K57_K15_40.md` (форма — K56/K55/K53). Контракт: `KARTOCHKA_40.md`, «Определение новых полей». Не коммитить. Гейты записаны до первой правки кода; EVIDENCE — после прогона.
Совместимость обязательна: каждое поле — вместе с `ves.mnozhitel`, `ves.posle`, `zapas_do_celi`, `porog_storon`, `zapret_korotkih`, `ili`, `maks_signalov`.

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k57_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `326 passed` (`_po_sigme` 19, `_otbor` 40, `_sovmestimost` 10, `_oshibki` 103, `_hesh` 8, `_chestnost` 122, `_schet` 8, `_mutanty` 16) — ЗАКРЫТ

## G2 мутанты падают (≥ 3 на поле; `po_sigme` — день D в σ, медиана без самой, `znak` перепутан, предел не действует; `otbor_po_itogu` — день D в итоге, итог только по состоявшимся, `R ≥ 0`, `n ≤ m`; `pauza_bumagi` — календарные дни, k−1)
CHECK: `python3 -m pytest tests/test_kontr_pr_k57_mutanty.py -v -p no:cacheprovider`
EXPECT: все passed (мутант пойман)
EVIDENCE: `16 passed` = известные ответы на настоящем коде (4: `po_sigme`, `posle` с `po_sigme`, `otbor_po_itogu`, `pauza_bumagi`) + 12 мутантов: `po_sigme` 4 (день D в σ, медиана без самой, `znak` перепутан, предел не действует) + 1 (исход дня `posle` без множителя); `otbor_po_itogu` 5 (день D в итоге, итог только по состоявшимся, нулевой итог разрешает, n ≤ m, итог без комиссии); `pauza_bumagi` 3 (календарные дни, k − 1, пропущенные сигналы продлевают паузу) — ЗАКРЫТ

## G3 весь набор `test_kontr_pr_*` (было 6375 passed; тесты `k52` — не в счёт)
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider -W ignore --deselect tests/test_kontr_pr_k52_instrumenty.py`
EXPECT: 0 failed; итоговая строка прогона
EVIDENCE: `6694 passed, 7 deselected in 324.55s (0:05:24)` (6368 прежних без `k52` + 326 новых; прежние тесты не правились) — ЗАКРЫТ

## G4 регресс кругов 1–39 побайтно (`sh docs/plany/kontr/instrumenty/regress.sh A B <tmp>`, три части параллельно)
CHECK: `regress.sh 1 13`; `14 26`; `27 39`
EXPECT: `plohih priznak: 0`, файлов > 0
EVIDENCE: 1–13: `sravneno fajlov: 81; plohih priznak: 0`; 14–26: `125; 0`; 27–39: `130; 0` (всего 336 файлов, расхождений 0); выполнено после последней правки кода (после прогона менялись только `DVIZHOK.md` и `GATES_K57.md`) — ЗАКРЫТ

## G5 хэши прежних вариантов не изменились; `null` новых полей в хэш не входит, значения входят; ошибки загрузки (значения, обязательные ключи, предел 17, несовместимость)
CHECK: `python3 -m pytest tests/test_kontr_pr_k57_hesh.py tests/test_kontr_pr_k57_oshibki.py tests/test_kontr_pr_k56_hesh.py tests/test_kontr_pr_variant.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `145 passed`; хэш каждого варианта кругов 1–39 (≥ 500) равен записанному в таблицах; `null` каждого поля и всех сразу не входит; 6 значений блока и 4 значения `po_sigme` × 2 стратегии входят и различны — ЗАКРЫТ

## G6 честность: порча баров после момента решения и будущих дней не меняет вес и решение
CHECK: `python3 -m pytest tests/test_kontr_pr_k57_*.py -q -p no:cacheprovider -k chestnost`
EXPECT: passed
EVIDENCE: `122 passed`: `po_sigme` — 2 знака × 3 дня × 2 исполнения × 5 зёрен (порча дня D с бара 1 при «закрытии t», с бара 2 при «следующем баре», все следующие дни у всех бумаг; бары входа, стороны, веса дней ≤ D те же); `otbor_po_itogu` и `pauza_bumagi` — 3 дня × 2 × 5 (решение те же и равно независимому перебору); контроли: порча прошлого дня меняет решение отбора и вес `po_sigme` — ЗАКРЫТ

## G7 общий счёт: число сделок `pokazateli_schet` равно прямому вызову блока; веса — прежним кодом (`vnutridnevnye.raschet`, шестой элемент сделки)
CHECK: `python3 -m pytest tests/test_kontr_pr_k57_schet.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `8 passed`: `po_sigme` при `mnozhitel` 1 и 2 (6 / 6), `po_sigme` + `posle` (7 / 7), `otbor_po_itogu` и `pauza_bumagi` при `mnozhitel` 1 и 2,5 (число сделок и ряды равны, ряды × `mnozhitel`); `pokazateli_schet.py` не менялся — ЗАКРЫТ

## G8 варианты с каждым новым полем проходят `krug --karta` на временной карточке (выход во временный каталог)
CHECK: `python3 -m moex_volatility.kontr.pravila.krug --karta 9999 --out <scratchpad>/k57/out9999 --varianty <scratchpad>/k57/karta` (карточка `KARTOCHKA_9999.json`: `TPS` — `po_sigme` + `posle`, `TOT` — `otbor_po_itogu` 3, `TPA` — `pauza_bumagi` 5; временные JSON вне репозитория)
EXPECT: код возврата 0; файлы `KRUG_9999*.csv` созданы
EVIDENCE: `RC=0`; 10 файлов `KRUG_9999*.csv`; сделок S1: `TPS` 68 / 60, `TOT` 63 / 51, `TPA` 61 / 55 («закрытие t» / «следующий бар») — как у пробного прогона G9 (AR02, AR05, AR08) — ЗАКРЫТ

## G9 пробный прогон на данных разработки (временные словари; только числа): сделок S1 / S2 по вариантам AR01–AR09 при обоих исполнениях; `po_sigme` — средний множитель; `otbor_po_itogu` — пропущенных сделок и бумаг, хотя бы раз пропущенных
CHECK: `PYTHONPATH=. python3 <scratchpad>/k57/probe_schet.py`
EXPECT: числа по каждому варианту
EVIDENCE: числа — в `DVIZHOK.md`, «Дополнение K57», абзац «Пробный счёт» (AR01–AR03: 68 · 60 / 63 · 55; AR04: 60 · 47 / 58 · 45; AR05: 63 · 51 / 61 · 49; AR06: 68 · 58 / 63 · 53; AR07: 64 · 57 / 59 · 52; AR08: 61 · 55 / 56 · 50; AR09: 60 · 54 / 55 · 49; средний множитель AR02 1,159 / 1,162 · 1,173 / 1,178, AR03 0,750 / 0,746 · 0,731 / 0,725) — ЗАКРЫТ

## G10 `DVIZHOK.md`, «Дополнение K57»; описание полей полно
CHECK: `grep -n "Дополнение K57" docs/plany/kontr/pravila/DVIZHOK.md`; `test_opisanie_polej_polnoe_i_v_dokumente_k57`
EXPECT: раздел есть; тест passed
EVIDENCE: раздел есть (строка 1113); тест passed (в G5): пять путей полей описаны и есть в документе — ЗАКРЫТ

## G11 владение и размер файлов
CHECK: `git status --short`; `wc -l` изменённых `.py`
EXPECT: только файлы владения K57; каждый ≤ 500 строк; `variant.py` не менялся (500)
EVIDENCE: изменены `razryv_otkr.py` (353), `ves.py` (78), `ves_dnya.py` (66), `variant_proverki.py` (63), `DVIZHOK.md`; `variant.py` не менялся (500); новые `ves_po_sigme.py` (92), `otbor_po_itogu.py` (57), `pauza_bumagi.py` (29), `tests/kontr_pr_k57.py`, `tests/test_kontr_pr_k57_*.py` (8 файлов ≤ 141 строки), `GATES_K57.md`; `vnutridnevnye.py`, `pokazateli_schet.py` и `obshchee_k5*.py` не менялись; в статусе также неотслеживаемый `moex_volatility/kontr/out/` (вне владения, не трогался) — ЗАКРЫТ

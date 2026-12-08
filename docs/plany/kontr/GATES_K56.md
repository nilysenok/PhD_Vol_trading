# GATES K56 — движок круга 39: `ves.na_den`, `razryv_otkr.cel2`, `ves.posle` (08.12.2026)

Задание: `docs/plany/kontr/zadaniya/K56_K15_39.md` (форма — K55/K53/K51/K49). Контракт: `KARTOCHKA_39.md`, «Определение новых полей». Не коммитить. Гейты записаны до первой правки кода; EVIDENCE — после прогона.

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k56_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `320 passed` (`_na_den` 10, `_posle` 25, `_cel2` 32, `_oshibki` 119, `_hesh` 8, `_chestnost` 103, `_schet` 5, `_mutanty` 18) — ЗАКРЫТ

## G2 мутанты падают (≥ 3 на поле; `na_den` — n до отбора `zapas_do_celi`, предел не действует; `cel2` — остаток закрыт на U1, комиссия остатка дважды; `posle` — день D в своём исходе, «любой из k», нулевой исход как убыток)
CHECK: `python3 -m pytest tests/test_kontr_pr_k56_mutanty.py -v -p no:cacheprovider`
EXPECT: все passed (мутант пойман)
EVIDENCE: `18 passed` = известные ответы на настоящем коде (3) + 15 мутантов: `na_den` 4 (n до отбора `zapas_do_celi`, предел не действует, n всегда 1, n + 1); `cel2` 6 (остаток на U1, остаток с полным весом, комиссия остатка дважды, сделка не одна, U2 после бара U1, запас до U2); `posle` 5 (день D в своём исходе, «любой из k», нулевой исход — убыток, нулевой исход — прибыль, исход без комиссии) — ЗАКРЫТ

## G3 весь набор `test_kontr_pr_*` (было 6023 passed; тесты `k52` — не в счёт)
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider -W ignore --deselect tests/test_kontr_pr_k52_instrumenty.py`
EXPECT: 0 failed; итоговая строка прогона
EVIDENCE: `6336 passed, 7 deselected in 286.58s (0:04:46)` (7 deselected — тесты `k52`; 6023 − 7 = 6016 прежних + 320 новых) — ЗАКРЫТ

## G4 регресс кругов 1–38 побайтно (`sh docs/plany/kontr/instrumenty/regress.sh A B <tmp>`, три части параллельно)
CHECK: `regress.sh 1 12`; `13 25`; `26 38`
EXPECT: `plohih priznak: 0`, файлов > 0
EVIDENCE: 1–12: `sravneno fajlov: 72; plohih priznak: 0`; 13–25: `124; 0`; 26–38: `130; 0` (всего 326 файлов, расхождений 0); выполнено после всех правок кода (`razryv_otkr.py`, `vnutridnevnye.py`, `variant_proverki.py`, `ves.py`, новые модули; с тех пор код не менялся) — ЗАКРЫТ

## G5 хэши прежних вариантов не изменились; `null` новых полей в хэш не входит, значения входят; ошибки загрузки (`mnozhitel` вместе с `na_den`, B > 17, c > B, x ≤ `cel`, значения, несовместимость)
CHECK: `python3 -m pytest tests/test_kontr_pr_k56_hesh.py tests/test_kontr_pr_k56_oshibki.py tests/test_kontr_pr_k55_hesh.py tests/test_kontr_pr_variant.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `_hesh` 8 + `_oshibki` 119 passed; хэш каждого варианта кругов 1–38 (≥ 500) равен записанному в таблицах; `null` каждого поля и всех сразу не входит; значения (4 `cel2` + 7 `ves` × 2 стратегии) входят и различны; `test_kontr_pr_variant.py` (полнота описания полей) и `_k55_hesh` — в полном прогоне G3 — ЗАКРЫТ

## G6 честность: порча баров после момента решения и будущих дней не меняет вес и решение; день D в свой исход не входит
CHECK: `python3 -m pytest tests/test_kontr_pr_k56_*.py -q -p no:cacheprovider -k chestnost`
EXPECT: passed
EVIDENCE: `103 passed`: `na_den` — 3 дня × 2 исполнения × 5 зёрен (порча дня D с бара 1 при «закрытии t», с бара 2 при «следующем баре», все следующие дни; сделки, бары входа, вес дней ≤ D те же); `posle` — 3 × 2 × 5 (то же); `cel2` — 4 сценария × 2 × 5 (сделка, бар входа, сторона, комиссия частей те же); контроли: порча прошлого дня меняет вес `posle`, убранный сигнал того же дня меняет вес `na_den`, порча меняет ряд; «день D в свой исход не входит» — мутант `posle` «день D в своём исходе» падает (G2) — ЗАКРЫТ

## G7 общий счёт: число сделок `pokazateli_schet` равно прямому вызову блока; показатели, зависящие от веса, — прежним кодом (`vnutridnevnye.raschet`, шестой элемент сделки)
CHECK: `python3 -m pytest tests/test_kontr_pr_k56_schet.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `5 passed`: `na_den` (15 сделок / 15, ряды равны), `posle` при `mnozhitel` 1 и 2 (7 / 7, ряды × `mnozhitel`), `cel2` при `mnozhitel` 1 и 2,5 (5 / 5, столько же, сколько без `cel2`); `pokazateli_schet.py` не менялся — ЗАКРЫТ

## G8 варианты с каждым новым полем проходят `krug --karta` на временной карточке (выход во временный каталог)
CHECK: `python3 -m moex_volatility.kontr.pravila.krug --karta 9999 --out <scratchpad>/k56/out9999 --varianty <scratchpad>/k56/karta` (карточка `KARTOCHKA_9999.json`: `TNA` — `na_den`, `TC2` — `cel2`, `TPO` — `posle`; временные JSON вне репозитория)
EXPECT: код возврата 0; файлы `KRUG_9999*.csv` созданы
EVIDENCE: код возврата 0; 10 файлов `KRUG_9999*.csv`; `TNA`: сделок S1 / S2 68 / 63 («закрытие t»), 60 / 55 («следующий бар») — как у пробного прогона G9 — ЗАКРЫТ

## G9 пробный прогон на данных разработки (временные словари; только числа): сделок S1 / S2 по вариантам карточки; `na_den` — дни по n (1…5); `cel2` — сделок с достигнутыми U1 / U2; `posle` — дней с изменённым весом
CHECK: `PYTHONPATH=. python3 <scratchpad>/k56/probe_schet.py`
EXPECT: числа по каждому варианту
EVIDENCE: числа — в `DVIZHOK.md`, «Дополнение K56», абзац «Пробный счёт» (AQ01–AQ03, AQ07–AQ09: 68 (22 / 46) · 60 (18 / 42) / 63 (18 / 45) · 55 (14 / 41); AQ06: 65 · 46 / 60 · 41; дни по n 1…4, n = 5 не встретилось; `cel2` AQ04 S1 «закрытие t»: 68 сделок, U1 54, U2 27) — ЗАКРЫТ

## G10 `DVIZHOK.md`, «Дополнение K56»; описание полей полно
CHECK: `grep -n "Дополнение K56" docs/plany/kontr/pravila/DVIZHOK.md`; `test_opisanie_polej_polnoe_i_v_dokumente_k56`
EXPECT: раздел есть; тест passed
EVIDENCE: раздел есть; тест passed (в G5): семь путей полей описаны и есть в документе — ЗАКРЫТ

## G11 владение и размер файлов
CHECK: `git status --short`; `wc -l` изменённых `.py`
EXPECT: только файлы владения K56; каждый ≤ 500 строк; `variant.py` не менялся (500)
EVIDENCE: изменены `razryv_otkr.py` (340), `vnutridnevnye.py` (180), `variant_proverki.py` (63), `ves.py` (73), `DVIZHOK.md`; `variant.py` не менялся (500); новые `cel2.py` (52), `ves_na_den.py` (46), `ves_posle.py` (57), `ves_dnya.py` (66), `tests/kontr_pr_k56.py` (92), `tests/test_kontr_pr_k56_*.py` (8 файлов ≤ 160), `GATES_K56.md`; в статусе также неотслеживаемый `moex_volatility/kontr/out/` (выходы прежних листов, не мои). Отступление от владения: нет — ЗАКРЫТ

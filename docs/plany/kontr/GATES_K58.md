# GATES K58 — движок круга 41: `razryv_otkr.porog_sigma`, `ili` с `sila = kvantil`, `razryv_otkr.cel_sigma` (08.12.2026)

Задание: `docs/plany/kontr/zadaniya/K58_K15_41.md` (форма — K57/K56/K55/K54/K53). Контракт: `KARTOCHKA_41.md`, «Определение новых полей». Не коммитить. Гейты записаны до первой правки кода; EVIDENCE — после прогона.
Совместимость обязательна: каждое поле — вместе с `ves.mnozhitel`, `ves.posle`, `zapas_do_celi`, `porog_storon`, `zapret_korotkih`, `ili`, `maks_signalov` (база круга AR01).

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k58_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `218 passed` (`_kvantil` 14, `_klassy` 23, `_sovmestimost` 10, `_oshibki` 89, `_hesh` 8, `_chestnost` 52, `_schet` 5, `_mutanty` 17) — ЗАКРЫТ

## G2 мутанты падают (≥ 3 на поле; `porog_sigma` — «только основное», класс перепутан, «≥» вместо «>», день D в σ; `kvantil` — день D в истории, меньше `okno` значений, «≤» вместо «<», «>» вместо «≥», порог стороны перепутан; `cel_sigma` — запас до общей цели, класс перепутан, «≥», цель класса для всех, уровень по общей цели)
CHECK: `python3 -m pytest tests/test_kontr_pr_k58_mutanty.py -v -p no:cacheprovider`
EXPECT: все passed (мутант пойман)
EVIDENCE: `17 passed` = известные ответы на настоящем коде (3: `porog_sigma`, `kvantil`, `cel_sigma`) + 14 мутантов: `porog_sigma` 4, `kvantil` 5 (4 в `kvantil.py` + подмена порога стороны в `storony.signal_svoi_ili`), `cel_sigma` 5. Мутант «стороны внутри `kvantil.signal` перепутаны» эквивалентен (сторона по знаку разрыва в `ili.signal`) — отброшен, записано в `DVIZHOK.md` — ЗАКРЫТ

## G3 весь набор `test_kontr_pr_*` (было 6733 passed; тесты `k52` — не в счёт)
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider -W ignore --deselect tests/test_kontr_pr_k52_instrumenty.py`
EXPECT: 0 failed; итоговая строка прогона
EVIDENCE: `6944 passed, 7 deselected in 329.38s (0:05:29)` (6726 прежних без `k52` + 218 новых; прежние тесты не правились) — ЗАКРЫТ

## G4 регресс кругов 1–40 побайтно (`sh docs/plany/kontr/instrumenty/regress.sh A B <tmp>`, три части параллельно)
CHECK: `regress.sh 1 14`; `15 27`; `28 40`
EXPECT: `plohih priznak: 0`, файлов > 0
EVIDENCE: 1–14: `sravneno fajlov: 90; plohih priznak: 0`; 15–27: `126; 0`; 28–40: `130; 0` (всего 346 файлов, расхождений 0); выполнено после последней правки кода (после прогона менялись только `DVIZHOK.md`, `GATES_K58.md` и тесты) — ЗАКРЫТ

## G5 хэши прежних вариантов не изменились; `null` новых полей в хэш не входит, значения входят; ошибки загрузки
CHECK: `python3 -m pytest tests/test_kontr_pr_k58_hesh.py tests/test_kontr_pr_k58_oshibki.py tests/test_kontr_pr_k57_hesh.py tests/test_kontr_pr_variant.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `131 passed`; хэш каждого варианта кругов 1–40 (≥ 500) равен записанному в таблицах; `null` каждого поля и обоих сразу не входит; 7 значений блока и 4 значения `kvantil` × 2 стратегии входят и различны — ЗАКРЫТ

## G6 честность: порча баров после момента решения и будущих дней не меняет решение
CHECK: `python3 -m pytest tests/test_kontr_pr_k58_chestnost.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `52 passed`: классы σ / `cel_sigma` / `zapas_do_celi` — 3 дня × 2 исполнения × 5 зёрен (порча дня D с бара 1 при «закрытии t», с бара 2 при «следующем баре», все следующие дни у всех бумаг; бары входа и стороны дней ≤ D те же); `kvantil` — 2 разрыва × 2 × 5 (решение то же); контроли: порча прошлого дня меняет решение (классы и `kvantil`) — ЗАКРЫТ

## G7 общий счёт: число сделок `pokazateli_schet` равно прямому вызову блока
CHECK: `python3 -m pytest tests/test_kontr_pr_k58_schet.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `5 passed`: `porog_sigma` при `mnozhitel` 1 и 1,8, `cel_sigma` при `mnozhitel` 1 и 2, `kvantil` (число сделок и ряды равны, ряды × `mnozhitel`); `pokazateli_schet.py` не менялся — ЗАКРЫТ

## G8 варианты с каждым новым полем проходят `krug --karta` на временной карточке (выход во временный каталог)
CHECK: `python3 -m moex_volatility.kontr.pravila.krug --karta 9999 --out <scratchpad>/k58/out9999 --varianty <scratchpad>/k58/karta` (карточка `KARTOCHKA_9999.json`: `TPS` — `porog_sigma` (AS01), `TKV` — `kvantil` (AS05), `TCS` — `cel_sigma` (AS07); временные JSON вне репозитория)
EXPECT: код возврата 0; файлы `KRUG_9999*.csv` созданы
EVIDENCE: `RC=0`; 10 файлов `KRUG_9999*.csv`; сделок S1: `TPS` 80 / 72, `TKV` 132 / 119, `TCS` 68 / 63 («закрытие t» / «следующий бар») — как у пробного прогона G9 (AS01, AS05, AS07) — ЗАКРЫТ

## G9 пробный прогон на данных разработки (временные словари; только числа): сделок S1 / S2 по вариантам AS01–AS09 при обоих исполнениях; для `kvantil` — число добавленных условием сделок
CHECK: `PYTHONPATH=. python3 <scratchpad>/k58/probe_schet.py`
EXPECT: числа по каждому варианту
EVIDENCE: числа — в `DVIZHOK.md`, «Дополнение K58», абзац «Пробный счёт» (AR01 совпадает с карточкой: 68 · 60 / 63 · 55; AS01 80 · 72 / 73 · 65; AS02 75 · 67 / 70 · 62; AS03 40 · 34 / 37 · 31; AS07, AS08 68 · 63 / 63 · 58; AS09 67 · 54 / 62 · 49; `kvantil`: AS04 254 · 225 / 256 · 227, AS05 132 · 119 / 138 · 124, AS06 306 · 272 / 308 · 274; добавлено условием: AS04 212 · 189 / 207 · 185, AS05 89 · 82 / 88 · 81, AS06 264 · 236 / 259 · 232) — ЗАКРЫТ

## G10 `DVIZHOK.md`, «Дополнение K58»; описание полей полно
CHECK: `grep -n "Дополнение K58" docs/plany/kontr/pravila/DVIZHOK.md`; `test_opisanie_polej_polnoe_i_v_dokumente_k58`
EXPECT: раздел есть; тест passed
EVIDENCE: раздел есть (строка 1136); тест passed (в G5): пять путей полей описаны и есть в документе, `kvantil` — в описании `razryv_otkr.ili.sila` — ЗАКРЫТ

## G11 владение и размер файлов
CHECK: `git status --short`; `wc -l` изменённых `.py`
EXPECT: только файлы владения K58; каждый ≤ 500 строк; `variant.py` не менялся (500)
EVIDENCE: изменены `razryv_otkr.py` (360), `ili.py` (64), `storony.py` (90), `vnutridnevnye.py` (183), `ves_po_sigme.py` (97), `variant_proverki.py` (63), `DVIZHOK.md`; `variant.py` не менялся (500); новые `klass_sigma.py` (58), `kvantil.py` (33), `porog_sigma.py` (52), `cel_sigma.py` (41), `tests/kontr_pr_k58.py`, `tests/test_kontr_pr_k58_*.py` (8 файлов ≤ 157 строк), `GATES_K58.md`; `pokazateli_schet.py` и `obshchee_k5*.py` не менялись; в статусе также неотслеживаемый `moex_volatility/kontr/out/` (вне владения, не трогался) — ЗАКРЫТ

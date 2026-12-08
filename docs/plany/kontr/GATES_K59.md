# GATES K59 — движок круга 42: `ves.tormoz`, `razryv_otkr.otrasl_odin`, `razryv_otkr.vchera_obem` (08.12.2026)

Задание: `docs/plany/kontr/zadaniya/K59_K15_42.md` (форма — K58/K57/K56). Контракт: `KARTOCHKA_42.md`, «Определение новых полей». Не коммитить. Гейты записаны до первой правки кода; EVIDENCE — после прогона.
Совместимость обязательна: каждое поле — вместе с `ves.mnozhitel`, `ves.posle`, `zapas_do_celi`, `porog_storon`, `zapret_korotkih`, `ili`, `maks_signalov` (база круга AR01).

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k59_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `300 passed` (`_tormoz` 23, `_otrasl` 16, `_obem` 14, `_oshibki` 108, `_hesh` 8, `_chestnost` 84, `_sovmestimost` 10, `_schet` 7, `_mutanty` 30) — ЗАКРЫТ

## G2 мутанты падают (≥ 3 на поле): `tormoz` — «>» вместо «≥», ряд без тормоза, день D в П, ряд с начала данных, базовый вес `posle` потерян; `otrasl_odin` — сама бумага соседом, чужие группы соседями, любой знак, режим перепутан; `vchera_obem` — день D−1 в медиане, объём дня D, строгие границы
CHECK: `python3 -m pytest tests/test_kontr_pr_k59_mutanty.py -v -p no:cacheprovider`
EXPECT: все passed (мутант пойман)
EVIDENCE: `30 passed` = известные ответы на настоящем коде (3 поля × 2 исполнения = 6) + мутанты × 2 исполнения: `tormoz` 5, `otrasl_odin` 4, `vchera_obem` 3 (12 мутантов, 24 прогона) — ЗАКРЫТ

## G3 просадка тормоза = показатель «Просадка» (`metriki.metriki_bumagi`): ряд по дням имеет наибольшее значение, равное показателю, на синтетике и на данных разработки
CHECK: `test_kontr_pr_k59_tormoz.py` (синтетика); `PYTHONPATH=. python3 <scratchpad>/k59/probe_prosadka.py` (разработка)
EXPECT: равенство (допуск 1e-12)
EVIDENCE: синтетика — `test_ryad_ravenn_ryadu_pokazatelya_prosadka` (ряд общего счёта с `mnozhitel` 2, оба исполнения, 17 бумаг) и `test_tekushchaya_ravna_formule_pokazatelya_na_sluchajnyh_ryadah` (30 случайных рядов, точное равенство) passed; разработка (AT01, S1 и S2, e0 и e1): максимальное расхождение по 17 бумагам 2,2·10⁻¹⁶, просадка стратегии (среднее по бумагам) ряд = показатель (S1 1,931383 · 1,829935; S2 1,800654 · 1,727729) — ЗАКРЫТ. Своя функция (`ves_tormoz.tekushchaya`): код показателя по дням вызвать нельзя без правки `metriki.py` (вне владения)

## G4 при счёте периода ряд просадки начинается с начала периода, а не с начала данных
CHECK: тест `test_ryad_nachinaetsya_s_nachala_perioda` (`barnye_ryady` с началом периода внутри данных); мутант `ryad_s_nachala_dannyh`
EXPECT: passed; просадка до начала периода веса не меняет; мутант падает
EVIDENCE: passed (2 исполнения); при начале периода в день без сделок (индекс 2) вес первой сделки периода 1 (П = 0), при счёте с начала данных тот же день тормозится (0,5) — разные ответы; мутант с границами периода «с первого бара данных» даёт другие веса — ЗАКРЫТ. Сценарий ворот считает отдельным источником (`vorota/`, с 03.01.2022 по документации `dannye_tf.py`; данные не читались) — единого прогона с разработкой нет

## G5 весь набор `test_kontr_pr_*` (`k52` — не в счёт)
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider -W ignore --deselect tests/test_kontr_pr_k52_instrumenty.py`
EXPECT: 0 failed; итоговая строка прогона
EVIDENCE: `7276 passed, 7 deselected in 346.45s (0:05:46)` (прежние тесты не правились; первый прогон дал 1 падение прежнего теста `test_mutanty_na_den[n_do_otbora_zapas]` — отбор стоял между `continue` проверки `zapas_do_celi` и строкой `ix, px = x, vh.c[x]`, на которую опирается мутант K56; отбор перенесён после этой строки, прогон повторён) — ЗАКРЫТ

## G6 регресс кругов 1–41 побайтно (`sh docs/plany/kontr/instrumenty/regress.sh A B <tmp>`, три части параллельно)
CHECK: `regress.sh 1 14`; `15 28`; `29 41`
EXPECT: `plohih priznak: 0`, файлов > 0
EVIDENCE: 1–14: `sravneno fajlov: 90; plohih priznak: 0`; 15–28: `136; 0`; 29–41: `130; 0` (всего 356 файлов, расхождений 0); выполнено после последней правки кода (после прогона менялись только `DVIZHOK.md`, `GATES_K59.md`) — ЗАКРЫТ

## G7 хэши прежних вариантов не изменились; `null` новых полей в хэш не входит, значения входят; ошибки загрузки
CHECK: `python3 -m pytest tests/test_kontr_pr_k59_hesh.py tests/test_kontr_pr_k59_oshibki.py tests/test_kontr_pr_k58_hesh.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: входят в G1 и G5 (`_hesh` 8, `_oshibki` 108): хэш каждого варианта кругов 1–41 (≥ 500) равен записанному в таблицах; `null` каждого поля и всех трёх сразу не входит; 22 значения (11 записей × 2 стратегии) входят и различны; ошибки загрузки: значения, обязательные ключи, лишние ключи, предел 17, `tormoz` при `po_sile` / `storony` / `na_den` / блоках `polosa_chas`, `polosa_den`, прочие поля блока — ЗАКРЫТ

## G8 честность: порча баров после момента решения и будущих дней не меняет вес и решение
CHECK: `python3 -m pytest tests/test_kontr_pr_k59_chestnost.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `84 passed`: тормоз — 4 дня × 2 исполнения × 5 зёрен (порча дня D с бара 1 при «закрытии t», с бара 2 при «следующем баре» и всех следующих дней: веса и бары входа дней ≤ D те же); `otrasl_odin` (`odin`, `vmeste`) и `vchera_obem` (`maks`, `min`) — 2 × 2 × 5 (бар входа и сторона дней ≤ D те же; объём дня D и будущих дней — ещё и 0 / 1 / 10⁹); контроли: порча прошлого дня меняет вес тормоза и решение `otrasl_odin` — ЗАКРЫТ

## G9 общий счёт: число сделок `pokazateli_schet` равно прямому вызову блока; совместимость с базой AR01
CHECK: `python3 -m pytest tests/test_kontr_pr_k59_schet.py tests/test_kontr_pr_k59_sovmestimost.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `17 passed` (`_schet` 7: тормоз при `mnozhitel` 1 и 1,8 — число сделок, позиция, доход, комиссия, сделки равны прямому вызову × `mnozhitel`; `otrasl_odin` обоих режимов; `vchera_obem` при `mnozhitel` 1 и 2; `_sovmestimost` 10: база AR01 с новыми полями, отбор после `maks_signalov` и `zapas_do_celi` и до паузы бумаги, вес `posle` и тормоза по сделкам после отбора); `pokazateli_schet.py` не менялся — ЗАКРЫТ

## G10 варианты с каждым новым полем проходят `krug --karta` на временной карточке (выход во временный каталог)
CHECK: `python3 -m moex_volatility.kontr.pravila.krug --karta 9999 --out <scratchpad>/k59/out9999b --varianty <scratchpad>/k59/karta` (карточка `KARTOCHKA_9999.json`: `TTR` — `tormoz` (AT01), `TOD` — `otrasl_odin` (AT04), `TVO` — `vchera_obem` (AT07); временные JSON вне репозитория)
EXPECT: код возврата 0; файлы `KRUG_9999*.csv` созданы
EVIDENCE: `RC=0`; 10 файлов `KRUG_9999*.csv`; сделок S1 / S2 («закрытие t» · «следующий бар»): `TTR` 68 / 63 · 60 / 55, `TOD` 50 / 48 · 44 / 42, `TVO` 37 / 33 · 32 / 28 — как у пробного прогона G11 (AT01, AT04, AT07) — ЗАКРЫТ

## G11 пробный прогон на данных разработки (временные словари; только числа): сделок S1 / S2 по вариантам AT01–AT09 при обоих исполнениях; для `tormoz` — число дней с уменьшенным весом
CHECK: `PYTHONPATH=. python3 <scratchpad>/k59/probe_schet.py`
EXPECT: числа по каждому варианту
EVIDENCE: числа — в `DVIZHOK.md`, «Дополнение K59», абзац «Пробный счёт» (AR01 совпадает с карточкой: 68 · 60 / 63 · 55; AT01–AT03 те же сделки, дней с тормозом: AT01 S1 30 · 30, S2 14 · 16; AT02 0; AT03 S1 19 · 20, S2 16 · 23; AT04 50 · 44 / 48 · 42; AT05 61 · 54 / 58 · 51; AT06 18 · 16 / 15 · 13; AT07 37 · 32 / 33 · 28; AT08 46 · 39 / 41 · 34; AT09 31 · 28 / 30 · 27); прогон повторён после последней правки кода — числа те же — ЗАКРЫТ

## G12 `DVIZHOK.md`, «Дополнение K59»; описание полей полно
CHECK: `grep -n "Дополнение K59" docs/plany/kontr/pravila/DVIZHOK.md`; `test_opisanie_polej_polnoe_i_v_dokumente_k59`
EXPECT: раздел есть; тест passed
EVIDENCE: раздел есть (в конце файла); тест passed (в G1): восемь путей полей описаны и есть в документе — ЗАКРЫТ

## G13 владение и размер файлов
CHECK: `git status --short`; `wc -l` изменённых `.py`
EXPECT: только файлы владения K59; каждый ≤ 500 строк; `variant.py` не менялся (500)
EVIDENCE: изменены `razryv_otkr.py` (368), `vnutridnevnye.py` (186), `ves.py` (83), `ves_dnya.py` (74), `variant_proverki.py` (63), `obshchee_k54.py`, `DVIZHOK.md`; `variant.py` не менялся (500); новые `ves_tormoz.py` (96), `otrasl_odin.py` (108), `vchera_obem.py` (63), `tests/kontr_pr_k59.py`, `tests/test_kontr_pr_k59_*.py` (9 файлов ≤ 152 строк), `GATES_K59.md`; `pokazateli_schet.py` не менялся; в статусе также неотслеживаемый `moex_volatility/kontr/out/` (вне владения, не трогался) — ЗАКРЫТ

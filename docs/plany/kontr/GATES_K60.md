# GATES K60 — движок круга 43: `razryv_otkr.sklonnost`, `razryv_otkr.bez_bumag`, `razryv_otkr.filtr_korotkih` (08.12.2026)

Задание: `docs/plany/kontr/zadaniya/K60_K15_43.md` (форма — K59/K58/K57; `filtr_dlinnyh` K48 — образец фильтра стороны). Контракт: `KARTOCHKA_43.md`, «Определение новых полей». Не коммитить. Гейты записаны до первой правки кода; EVIDENCE — после прогона.
Совместимость обязательна: каждое поле — вместе с `ves.mnozhitel`, `ves.posle`, `zapas_do_celi`, `porog_storon`, `zapret_korotkih`, `ili`, `maks_signalov` (база AR01).

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k60_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `259 passed` (`_sklonnost` 24, `_bez_bumag` 9, `_filtr` 31, `_oshibki` 111, `_hesh` 8, `_chestnost` 42, `_sovmestimost` 11, `_schet` 9, `_mutanty` 14) — ЗАКРЫТ

## G2 мутанты падают (≥ 3 на поле): `sklonnost` — день D в окне, меньше okno пар допускается, знак «≥ c», граница строгая; `bez_bumag` — исключение до счёта `maks_signalov`, только покупки, инверсия списка, только первый тикер; `filtr_korotkih` — фильтр и на длинные, день D в средней, `znak` перепутан, нестрогое сравнение, режим индекса потерян
CHECK: `python3 -m pytest tests/test_kontr_pr_k60_mutanty.py -v -p no:cacheprovider`
EXPECT: все passed (мутант пойман)
EVIDENCE: `14 passed` = известные ответы настоящего кода (1) + мутанты: `sklonnost` 4, `bez_bumag` 4, `filtr_korotkih` 5 (13 мутантов) — ЗАКРЫТ

## G3 `filtr_korotkih` и `filtr_dlinnyh` — одна общая функция (`storony.filtr`), не копия
CHECK: тест `test_filtr_dlinnyh_i_korotkih_odna_funkciya` (в `_filtr`); прежние мутанты K48 (`test_kontr_pr_k48_mutanty.py`) на обобщённой функции
EXPECT: passed
EVIDENCE: тест passed (оба поля вызывают `storony.filtr`: `f` = None / поле `filtr_korotkih`, `nizhe=True`); K48 мутанты passed в полном прогоне G4 (текст строк `storony.py`, на которые они опираются, сохранён) — ЗАКРЫТ

## G4 весь набор `test_kontr_pr_*` (`k52` — не в счёт)
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider -W ignore --deselect tests/test_kontr_pr_k52_instrumenty.py`
EXPECT: 0 failed; итоговая строка (до K60 было 7315 passed; 7315 включало 7 тестов `k52`)
EVIDENCE: `7567 passed, 7 deselected in 348.20s (0:05:48)` (= 7308 прежних + 259 новых; прежние тесты не правились) — ЗАКРЫТ

## G5 регресс кругов 1–42 побайтно (`sh docs/plany/kontr/instrumenty/regress.sh A B <tmp>`, три части параллельно)
CHECK: `regress.sh 1 14`; `15 28`; `29 42`
EXPECT: `plohih priznak: 0`, файлов > 0
EVIDENCE: 1–14: `sravneno fajlov: 90; plohih priznak: 0`; 15–28: `136; 0`; 29–42: `140; 0` (всего 366 файлов, расхождений 0); выполнено после последней правки кода (после прогона менялись только тесты, `DVIZHOK.md`, `GATES_K60.md`) — ЗАКРЫТ

## G6 хэши прежних вариантов не изменились; `null` новых полей не входит в хэш, значения входят; ошибки загрузки (в т. ч. пустой список и неизвестный тикер у `bez_bumag`)
CHECK: `python3 -m pytest tests/test_kontr_pr_k60_hesh.py tests/test_kontr_pr_k60_oshibki.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `119 passed` (входят в G1): хэш каждого варианта кругов 1–42 (≥ 500) равен записанному; `null` каждого поля и всех трёх сразу не входит; 20 значений (10 записей × 2 стратегии) входят и различны (порядок тикеров входит); ошибки загрузки — ЗАКРЫТ

## G7 честность: порча баров дня D и будущих дней не меняет допуск и решение
CHECK: `python3 -m pytest tests/test_kontr_pr_k60_chestnost.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `42 passed`: 4 сценария (`sklonnost`, `filtr` trend и rynok, `bez_bumag`) × 2 исполнения × 5 зёрен порчи (день D с бара 1 при «закрытии t», с бара 2 при «следующем баре» и три будущих дня); контроль: порча вчерашнего дня и дня окна меняет решение (`filtr`), положительная корреляция в окне закрывает сделку (`sklonnost`) — ЗАКРЫТ

## G8 общий счёт: число сделок `pokazateli_schet` равно прямому вызову блока; совместимость с базой AR01
CHECK: `python3 -m pytest tests/test_kontr_pr_k60_schet.py tests/test_kontr_pr_k60_sovmestimost.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `20 passed` (`_schet` 9: три поля при `mnozhitel` 1 и 1,8 — сделки, позиция, доход, комиссия равны прямому вызову × `mnozhitel`; `_sovmestimost` 11: база AR01 с новыми полями, отбор после `maks_signalov`, вес `posle` по сделкам после отбора); `pokazateli_schet.py` не менялся — ЗАКРЫТ

## G9 `krug --karta` на временной карточке с каждым новым полем (временные JSON вне репозитория)
CHECK: `python3 -m moex_volatility.kontr.pravila.krug --karta 9999 --out <scratchpad>/k60/out9999 --varianty <scratchpad>/k60/karta` (`TSK` — `sklonnost` (AU02), `TFK` — `filtr_korotkih` trend (AU07), `TRN` — `filtr_korotkih` rynok (AU09), `TBB` — `bez_bumag` проверочный список из двух бумаг, не список карточки)
EXPECT: код возврата 0; файлы `KRUG_9999*.csv` созданы
EVIDENCE: `RC=0`; 10 файлов `KRUG_9999*.csv`; сделок S1 / S2 («закрытие t» · «следующий бар»): `TSK` 34 / 32 · 29 / 27, `TFK` 50 / 46 · 44 / 40, `TRN` 43 / 39 · 37 / 33, `TBB` 58 / 53 · 53 / 48 — как у пробного прогона G10 — ЗАКРЫТ

## G10 пробный прогон на данных разработки (временные словари; только числа): сделок S1 / S2 по AU01–AU03 и AU07–AU09, оба исполнения (списки `bez_bumag` не строить)
CHECK: `PYTHONPATH=. python3 <scratchpad>/k60/probe_schet.py`
EXPECT: числа по каждому варианту; AR01 совпадает с карточкой (68 · 60 / 63 · 55)
EVIDENCE: числа — в `DVIZHOK.md`, «Дополнение K60», абзац «Пробный счёт» (AR01 68 · 60 / 63 · 55; AU01 54 · 47 / 50 · 43; AU02 34 · 29 / 32 · 27; AU03 25 · 21 / 24 · 20; AU07 50 · 44 / 46 · 40; AU08 40 · 34 / 35 · 29; AU09 43 · 37 / 39 · 33); длинные AU07–AU09 равны AR01, короткие AU07 + AU08 = короткие AR01 — ЗАКРЫТ

## G11 `DVIZHOK.md`, «Дополнение K60»; описание полей полно
CHECK: `grep -n "Дополнение K60" docs/plany/kontr/pravila/DVIZHOK.md`; `test_opisanie_polej_polnoe_i_v_dokumente_k60`; `test_opisanie_polej_polnoe_i_v_dokumente` (прежний)
EXPECT: раздел есть; тесты passed
EVIDENCE: раздел есть (в конце файла); тесты passed (в G1 и G4): шесть путей полей описаны и есть в документе — ЗАКРЫТ

## G12 владение и размер файлов
CHECK: `git status --short`; `wc -l` изменённых `.py`
EXPECT: только файлы владения K60; каждый ≤ 500 строк
EVIDENCE: изменены `razryv_otkr.py` (373), `vnutridnevnye.py` (189), `storony.py` (96), `variant.py` (500 — было 500: ветка `dict` обобщена до `dict | tuple`, число строк то же), `variant_proverki.py`, `DVIZHOK.md`; новые `sklonnost.py` (53), `bez_bumag.py` (30), `filtr_korotkih.py` (45), `dopusk_k60.py` (23), `tests/kontr_pr_k60.py`, `tests/test_kontr_pr_k60_*.py` (9 файлов ≤ 157 строк), `GATES_K60.md`; `pokazateli_schet.py` не менялся; в статусе также неотслеживаемый `moex_volatility/kontr/out/` (вне владения, не трогался) — ЗАКРЫТ

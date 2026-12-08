# GATES K55 — движок круга 38: `razryv_otkr.rynok_bar1`, `razryv_otkr.pered`, `razryv_otkr.zapas_do_celi` (08.12.2026)

Задание: `docs/plany/kontr/zadaniya/K55_K15_38.md` (форма — K53/K51). Контракт: `KARTOCHKA_38.md`, «Определение новых полей». Не коммитить. Гейты записаны до первой правки кода; EVIDENCE — после прогона.

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k55_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `298 passed` (`_rynok_bar1` 94, `_pered` 71, `_zapas` 39, `_oshibki` 61, `_hesh` 8, `_mutanty` 25) — ЗАКРЫТ

## G2 мутанты падают (≥ 2 на поле; `rynok_bar1` — медиана с самой бумагой, первые два бара; `pered` — день D в R5 / в серию, `znak` перепутан, σ другим кодом; `zapas_do_celi` — E = закрытие первого бара при следующем баре, запас от цены открытия дня / не в процентах от E)
CHECK: `python3 -m pytest tests/test_kontr_pr_k55_mutanty.py -v -p no:cacheprovider`
EXPECT: все passed (мутант пойман)
EVIDENCE: `25 passed` = известные ответы на настоящем коде (4 + 5 + 1) + 15 мутантов: `rynok_bar1` 4 (медиана с самой бумагой, первые два бара, protiv ↔ po, порог «пять бумаг» → четыре), `pered` 5 (день D в R5, день D в серии, `znak` перепутан, σ по пяти дням, граница строгая), `zapas_do_celi` 6 (E = закрытие первого бара, E = открытие дня при следующем баре, не в процентах, короткая без знака, не от E, граница строгая) — ЗАКРЫТ

## G3 весь набор `test_kontr_pr_*` (было 5693 passed; тесты `k52` — не в счёт)
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider -W ignore --deselect tests/test_kontr_pr_k52_instrumenty.py`
EXPECT: 0 failed; итоговая строка прогона
EVIDENCE: `5984 passed, 7 deselected in 283.11s (0:04:43)` (7 deselected — тесты `k52`; прежние 5693 включали их, поэтому 5686 прежних + 298 новых) — ЗАКРЫТ

## G4 регресс кругов 1–37 побайтно (`sh docs/plany/kontr/instrumenty/regress.sh A B <tmp>`, три части параллельно)
CHECK: `regress.sh 1 12`; `13 24`; `25 37`
EXPECT: `plohih priznak: 0`, файлов > 0
EVIDENCE: 1–12: `sravneno fajlov: 72; plohih priznak: 0`; 13–24: `114; 0`; 25–37: `130; 0` (всего 316 файлов, расхождений 0); выполнено после правки `razryv_otkr.py`, `vnutridnevnye.py`, `variant_proverki.py` (код с тех пор не менялся) — ЗАКРЫТ

## G5 хэши прежних вариантов не изменились; `null` новых полей в хэш не входит, значения входят; ошибки загрузки
CHECK: `python3 -m pytest tests/test_kontr_pr_k55_hesh.py tests/test_kontr_pr_k55_oshibki.py tests/test_kontr_pr_k53_hesh.py tests/test_kontr_pr_variant.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `102 passed`; хэш каждого варианта кругов 1–37 (≥ 500) равен записанному в таблицах; `null` каждого поля и всех сразу не входит; 12 значений × 2 стратегии входят и различны; ошибки загрузки — `_oshibki` (61) — ЗАКРЫТ

## G6 честность: порча баров после момента решения не меняет отбор (`rynok_bar1`: после первого бара; `zapas_do_celi` при следующем баре: после открытия второго; `pered`: бары дня D после решения и будущие дни); контроли — меняют
CHECK: `python3 -m pytest tests/test_kontr_pr_k55_*.py -q -p no:cacheprovider -k chestnost`
EXPECT: passed
EVIDENCE: `70 passed`: `rynok_bar1` — 2 вида × 2 исполнения × 5 зёрен у всех 17 бумаг (с бара 1 при e = 0, с бара 2 при e = 1, плюс все следующие дни); `pered` — 3 условия × 2 × 5; `zapas_do_celi` — 2 стороны × 2 × 5 (при e = 1 порча high, low, close второго бара и баров с 3-го); сторона, бар и цена входа те же; контроли: закрытие первого бара, закрытие дня D−1, открытие второго бара меняют результат — ЗАКРЫТ

## G7 пробный прогон на данных разработки (временные словари; только числа сделок S1 / S2, длинных / коротких, по AP01–AP09)
CHECK: `PYTHONPATH=. python3 <scratchpad>/k55/probe_schet.py`
EXPECT: числа сделок по каждому варианту
EVIDENCE: (27.03.2015–30.12.2021, с дивидендами, база AL01 без `ves`; S1 / S2: всего (длинных / коротких); «закрытие t» · «следующий бар») база 68 (22 / 46) · 68 / 63 (18 / 45) · 63 (совпадает с карточкой: 68 / 63); AP01 1 (0 / 1) · 1 / 1 (0 / 1) · 1; AP02 2 (0 / 2) · 2 / 2 · 2; AP03 2 (0 / 2) · 2 / 2 · 2; AP04 16 (6 / 10) · 16 / 12 (3 / 9) · 12; AP05 29 (8 / 21) · 29 / 29 (8 / 21) · 29; AP06 12 (5 / 7) · 12 / 11 (4 / 7) · 11; AP07 68 (22 / 46) · 60 (18 / 42) / 63 (18 / 45) · 55 (14 / 41); AP08 66 (22 / 44) · 56 (17 / 39) / 61 (18 / 43) · 51 (13 / 38); AP09 58 (20 / 38) · 48 (15 / 33) / 54 (17 / 37) · 44 (12 / 32). **Находка:** первый бар рядов — аукцион открытия (09:50; r1 = 0 у 63–86 % дней по бумагам, M1 = 0 в 87 % дней SBER), поэтому AP01–AP03 дают 1–2 сделки вместо ожидаемых карточкой 25–45; определение не менялось (см. `DVIZHOK.md`, «Дополнение K55») — ЗАКРЫТ (числа получены; отклонение от ожиданий карточки вынесено в отчёт)

## G8 `DVIZHOK.md`, «Дополнение K55»; описание полей полно
CHECK: `grep -n "Дополнение K55" docs/plany/kontr/pravila/DVIZHOK.md`; `test_opisanie_polej_polnoe_i_v_dokumente_k55`
EXPECT: раздел есть; тест passed
EVIDENCE: раздел есть; `test_opisanie_polej_polnoe_i_v_dokumente_k55` passed (в G5): шесть путей полей описаны и есть в документе — ЗАКРЫТ

## G9 владение и размер файлов
CHECK: `git status --short`; `wc -l` изменённых `.py`
EXPECT: только файлы владения K55; каждый ≤ 500 строк; `variant.py` не менялся (500)
EVIDENCE: изменены `razryv_otkr.py` (333), `vnutridnevnye.py` (172), `variant_proverki.py` (63), `DVIZHOK.md`; `variant.py` не менялся (500); новые `rynok_bar1.py` (82), `pered.py` (75), `zapas_do_celi.py` (36), `tests/kontr_pr_k55.py` (118), `tests/test_kontr_pr_k55_*.py` (6 файлов ≤ 157), `GATES_K55.md`; в статусе только неотслеживаемый `moex_volatility/kontr/out/` (выходы прежних листов, не мои). Отступление от владения: нет — ЗАКРЫТ

# GATES K51 — движок круга 35: `ves.storony`, `razryv_otkr.cel_posle`, `razryv_otkr.oborot_rang`, `razryv_otkr.mediana_maks` (08.12.2026)

Задание: `docs/plany/kontr/zadaniya/K51_K15_35.md` (форма — K50/K49/K48). Контракт: `KARTOCHKA_35.md`, «Определение новых полей». Не коммитить. Гейты записаны до первой правки кода; EVIDENCE — после прогона.

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k51_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `194 passed` (`_ves_storony` 11, `_cel_posle` 12, `_oborot_rang` 10, `_mediana` 8, `_oshibki` 97, `_hesh` 8, `_chestnost` 33, `_mutanty` 15) — ЗАКРЫТ

## G2 мутанты падают (≥ 2 на поле; обязательные: `ves.storony` — стороны перепутаны, комиссия не умножена; `cel_posle` — выход по уровню, новый уровень с начала дня; `oborot_rang` — день D в окне, `hudshie` считает наибольшие; `mediana_maks` — медиана по закрытию первого бара, сравнение без модуля)
CHECK: `python3 -m pytest tests/test_kontr_pr_k51_mutanty.py -v -p no:cacheprovider`
EXPECT: все passed (мутант пойман)
EVIDENCE: `15 passed` = известные ответы на настоящем коде (1) + 14 мутантов: `ves.storony` 3 (стороны перепутаны, обе по `dlinnye`, комиссия входа не умножена), `cel_posle` 4 (выход по уровню при открытии за новым, новый уровень с начала дня, смена со следующего бара, `cel_posle.cel` не используется), `oborot_rang` 4 (день D в окне, `hudshie` — наибольшие, `luchshie` — наименьшие, VTBR без поправки K38b), `mediana_maks` 3 (медиана по закрытию первого бара, сравнение без модуля, бумага без σ считается нулём) — ЗАКРЫТ

## G3 весь набор `test_kontr_pr_*` (было 4858 passed)
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider -W ignore`
EXPECT: 0 failed (красные — по имени и причине; красные `k40e` — не в счёт, назвать отдельно); итоговая строка прогона
EVIDENCE: `5067 passed in 253.74s (0:04:13)` (= 4858 + 194 K51 + 15 — тесты `k40e`, добавленные параллельным листом за время работы; красных нет; прежние тесты не менялись) — ЗАКРЫТ

## G4 регресс кругов 1–34 побайтно (двумя половинами параллельно)
CHECK: `sh <scratchpad>/regress.sh 1 17 <tmp>` и `18 34`
EXPECT: `plohih priznak: 0`
EVIDENCE: 1–17: `sravneno fajlov: 117; plohih priznak: 0`; 18–34: `sravneno fajlov: 169; plohih priznak: 0` (всего 286); код после регресса не менялся (после регресса правились только тесты и `DVIZHOK.md`) — ЗАКРЫТ

## G5 хэши прежних вариантов не изменились; `null` новых полей в хэш не входит; значения входят; ошибки загрузки
CHECK: `python3 -m pytest tests/test_kontr_pr_k51_hesh.py tests/test_kontr_pr_k51_oshibki.py tests/test_kontr_pr_k50_hesh.py tests/test_kontr_pr_variant.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `138 passed`; хэш каждого варианта кругов 1–34 (≥ 500) равен записанному в таблицах (`test_hesh_variantov_kartochek_1_34_raven_zapisannomu_v_tablicah`); `null` каждого поля, всех четырёх сразу не входит; 12 значений × 2 стратегии (+ 3 размера × 2) входят и различны; ошибки загрузки (значения, ключи, условие 17, `c < cel`, взаимоисключение четырёх, поля прежних кругов, `diapazon`, `ves.po_sile`) — в `_oshibki` (97) — ЗАКРЫТ

## G6 честность: порча баров после момента решения и будущих дней не меняет отбор и размер (контроли — меняет)
CHECK: `python3 -m pytest tests/test_kontr_pr_k51_chestnost.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `33 passed`: `ves.storony` и `cel_posle` — 2 стороны × 2 исполнения × 5 зёрен порчи (бары дня D с номера e + 2 и следующие дни; бар, цена входа, сторона, размер те же); `oborot_rang` — 5 зёрен (объёмы дня D и позже, бары дня D с номера 2); `mediana_maks` — 5 зёрен (закрытие, high, low первого бара, остальные бары дня D; m и отбор те же); контроли: открытие дня D меняет цену входа и размер стороны, объём последнего дня окна меняет отбор, открытие первого бара бумаги меняет m — ЗАКРЫТ

## G7 пробный прогон на данных разработки (временные словари; только числа сделок S1 / S2, длинных / коротких, по вариантам AM01–AM11)
CHECK: `PYTHONPATH=. python3 <scratchpad>/k51/probe_schet.py`
EXPECT: числа сделок по каждому варианту
EVIDENCE: (27.03.2015–30.12.2021; оба исполнения дают одно и то же; S1 / S2: всего (длинных / коротких)) база AJ03 + запрет и AM01–AM06: 68 (22 / 46) / 63 (18 / 45); AM07 30 (13 / 17) / 25 (9 / 16); AM08 18 (7 / 11) / 15 (5 / 10); AM09 50 (15 / 35) / 48 (13 / 35); AM10 52 (11 / 41) / 50 (10 / 40); AM11 45 (11 / 34) / 43 (10 / 33). Контроль: AM08 + AM09 = 68 / 63 = база — ЗАКРЫТ

## G8 `DVIZHOK.md`, «Дополнение K51»; описание полей полно
CHECK: `grep -n "Дополнение K51" docs/plany/kontr/pravila/DVIZHOK.md`; `test_opisanie_polej_polnoe_i_v_dokumente`
EXPECT: раздел есть; тест passed
EVIDENCE: раздел есть; `test_opisanie_polej_polnoe_i_v_dokumente` passed (1 passed; и в G3) — ЗАКРЫТ

## G9 владение и размер файлов
CHECK: `git status --short`; `wc -l` изменённых `.py`
EXPECT: только файлы владения K51; каждый ≤ 500 строк
EVIDENCE: изменены `razryv_otkr.py` (312), `vnutridnevnye.py` (160), `ves.py` (67), `variant_proverki.py` (59), `DVIZHOK.md`; `variant.py` не менялся (500); новые `ves_storon.py` (51), `cel_posle.py` (55), `oborot_rang.py` (85), `mediana_razryva.py` (64), `obshchee_k51.py` (17), `tests/kontr_pr_k51.py` (81), `tests/test_kontr_pr_k51_*.py` (8 файлов ≤ 143), `GATES_K51.md`; в статусе чужое (K40e и выходы): `paket_ustoj.py`, `paket_ustoj_razr.py`, `vorota_ustoj_schet.py`, `PAKET_AL01*`, `USTOJCHIVOST_AL01*`, `GATES_K40e.md`, `test_kontr_pr_k40e_ustoj.py`, `moex_volatility/kontr/out/` — не мои — ЗАКРЫТ

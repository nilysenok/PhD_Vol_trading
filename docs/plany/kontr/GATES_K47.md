# GATES K47 — движок круга 31: `razryv_otkr.limit`, `.pereryv`, `.bez_otsechki`; `napravleniya = korotkie`; `ili` с `ves` (08.12.2026)

Задание: `docs/plany/kontr/zadaniya/K47_K15_31.md` (форма — K46/K44/K42). Контракт: `KARTOCHKA_31.md`, «Определение новых полей». Не коммитить. Гейты записаны до первой правки кода; EVIDENCE — после прогона.

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k47_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `138 passed` (`_limit` 22, `_kalendar` 12, `_hesh` 40, `_chestnost` 47, `_mutanty` 17) — ЗАКРЫТ

## G2 мутанты падают (≥ 2 на поле; обязательные: `limit` исполнение в первом баре при «следующем баре», `bez_otsechki` сдвиг на день)
CHECK: `python3 -m pytest tests/test_kontr_pr_k47_mutanty.py -v -p no:cacheprovider`
EXPECT: все passed (мутант пойман)
EVIDENCE: `17 passed`: `limit` 8 (исполнение в первом баре при следующем баре, `srok` от начала дня, всегда по L при гэпе, касание строгое, цель в баре входа по касанию, сторона цены перепутана, открытие за L не учитывается, цель с бара входа) + `pereryv` 4 (нестрогий, два дня не считаются, `bez`/`tolko` перепутаны, не применяется) + `bez_otsechki` 3 (сдвиг на день вперёд и назад, не применяется) + `napravleniya` 1 + контроль настоящего модуля 1 — ЗАКРЫТ

## G3 весь набор `test_kontr_pr_*` (было 3924 passed)
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider -W ignore`
EXPECT: 0 failed (красные — по имени и причине)
EVIDENCE: `4062 passed in 236.18s` (3924 + 138), 0 failed. Первый прогон: 2 красных `test_kontr_pr_k37_mutanty.py::test_mutant_maks_signalov_pojman[schet_korotkih_pri_dlinnyh / schet_tolko_dlinnyh]` — мутанты ищут точный текст строки счёта в `chislo_signalov`; причина в моём коде (строка переписана), текст строки восстановлен, тест не менялся — ЗАКРЫТ

## G4 регресс кругов 1–30 побайтно (двумя половинами параллельно)
CHECK: `sh <scratchpad>/regress.sh 1 15 <tmp>` и `16 30`
EXPECT: `plohih priznak: 0`
EVIDENCE: 1–15: `sravneno fajlov: 99; plohih priznak: 0`; 16–30: `sravneno fajlov: 147; plohih priznak: 0` (всего 246); код после регресса не менялся — ЗАКРЫТ

## G5 хэши прежних вариантов не изменились; `null` новых полей в хэш не входит; ошибки загрузки; `ili` + `ves` допустимо
CHECK: `python3 -m pytest tests/test_kontr_pr_k47_hesh.py tests/test_kontr_pr_k46_hesh.py tests/test_kontr_pr_variant.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: хэш каждого варианта кругов 1–30 (≥ 450) равен записанному (`test_hesh_variantov_kartochek_1_30_...`), `null` трёх полей не входит, значения входят (15 разных значений — 15 разных хэшей), ошибки загрузки (несовместимости ×18, `sila`, значения, `dividendy`), `ili` + `ves` (3 пары, граница 17) — в G1/G3 — ЗАКРЫТ

## G6 честность: порча баров после момента решения, будущих дней — отбор не меняет; `limit` — бары после исполнения не меняют факт и цену входа
CHECK: `python3 -m pytest tests/test_kontr_pr_k47_chestnost.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `47 passed` — `limit`: порча баров после бара исполнения (10 зёрен × 2 исполнения), будущих дней (6 зёрен × 2), контроли (испорчен бар исполнения / касание раньше — результат меняется); `pereryv`: порча баров после открытия и будущих дней (8 зёрен), даты — контроль; `bez_otsechki` (6 зёрен, контроль — отсечка днём раньше); `napravleniya` (6 зёрен × 3) — ЗАКРЫТ

## G7 пробные прогоны на данных разработки (временные JSON; только числа сделок S1 / S2 по вариантам AI01–AI12)
CHECK: `PYTHONPATH=. python3 <scratchpad>/k47/probe_schet.py`
EXPECT: сделок > 0 по каждому варианту (кроме названных «мало сделок»)
EVIDENCE: (27.03.2015–30.12.2021, S1 AH09 / S2 AF05; «закрытие t» / «следующий бар»; числа сделок S1 / S2) база без полей 93 / 83; AI01, AI02 — 93 / 83 (вес размер, не число); AI03 — 60 / 51 (оба); AI04 — 46 / 37 (оба); AI05 — 49 / 41 и 51 / 43; AI06 — 59 / 50 (оба); AI07 — 47 / 38; AI08 — 46 / 45 (47 + 46 = 93, 38 + 45 = 83); AI09 — 75 / 67; AI10 — 18 / 16 (75 + 18 = 93, 67 + 16 = 83); AI11 — 84 / 74; AI12 — 68 / 60. Меньше 50 сделок: AI04 (46 / 37), AI05 закрытие t (49 / 41), AI07, AI08, AI10, AI03 S2 (51 — на границе) — ЗАКРЫТ

## G8 DVIZHOK.md, «Дополнение K47»; `napravleniya` проверяет блок
CHECK: `grep -n "Дополнение K47" docs/plany/kontr/pravila/DVIZHOK.md`; `test_opisanie_polej_polnoe_i_v_dokumente`
EXPECT: раздел есть; тест passed
EVIDENCE: раздел есть; тест passed (в G3); блок `razryv_otkr` до K47 учитывал только `dlinnye` — добавлено `korotkie` (`razryv_otkr.napravleniya`, тест `test_napravleniya_blok_uchityvaet_storonu`) — ЗАКРЫТ

## G9 владение и размер файлов
CHECK: `git status --short`; `wc -l` изменённых `.py`
EXPECT: только файлы владения K47; каждый ≤ 500 строк
EVIDENCE: изменены `razryv_otkr.py` (267), `variant.py` (500, не вырос), `variant_proverki.py` (56), `DVIZHOK.md`; новые `limit_razryva.py` (57), `kalendar.py` (58), `tests/kontr_pr_k47.py` (67), `tests/test_kontr_pr_k47_*.py` (5 файлов ≤ 140), `GATES_K47.md`; `moex_volatility/kontr/out/` в статусе — не мой (не создавался листом) — ЗАКРЫТ

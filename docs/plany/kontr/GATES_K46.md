# GATES K46 — движок круга 30: блок `shok`, `razryv_otkr.sila = vchera_z / vchera_polosa`, `razryv_otkr.ili` (08.12.2026)

Задание: `docs/plany/kontr/zadaniya/K46_K15_30.md` (форма — K44/K42/K41/K35). Контракт: `KARTOCHKA_30.md`, «Определение новых полей». Не коммитить. Гейты записаны до первой правки кода; EVIDENCE — после прогона.

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k46_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `255 passed` (`_shok` 42, `_vchera` 68, `_ili` 6, `_chestnost` 60, `_hesh` 46, `_mutanty` 33) — ЗАКРЫТ

## G2 мутанты падают (≥ 2 на поле; обязательный: окно `shok` включает бар b)
CHECK: `python3 -m pytest tests/test_kontr_pr_k46_mutanty.py -v -p no:cacheprovider`
EXPECT: все passed (мутант пойман)
EVIDENCE: `33 passed`: `shok` 15 (окно включает бар b, ddof 0, полоса без условия предыдущего бара, стороны полосы / z перепутаны, последний бар дня допускается, `do` / `s` исключаются, вход «следующий бар» по закрытию b, цель от открытия b, цель в баре сигнала, удержание за конец дня, позиция не держит сигналы, `maks_signalov` нестрого, счёт по дням) + `vchera_*` 10 (вчерашний день в окне σ, ddof 0 у z и у полосы, стороны перепутаны, позавчера не проверяется, закрытие D−1 в окне полосы, открытие на цели / за целью допускается, цель в другую сторону) + интеграция 1 + `ili` 6 (сторона по условию, стороны перепутаны, `ili` не учитывается, «и» вместо «или», `okno` и `porog` от основного) + 1 контроль значимости сценариев — ЗАКРЫТ

## G3 весь набор `test_kontr_pr_*` (было 3636 passed)
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider -W ignore`
EXPECT: 0 failed (красные — по имени и причине)
EVIDENCE: `3891 passed in 229.68s` (3636 + 255), 0 failed — ЗАКРЫТ

## G4 регресс кругов 1–29 побайтно (двумя половинами параллельно)
CHECK: `sh <scratchpad>/regress.sh 1 14 <tmp>` и `15 29 <tmp>`
EXPECT: `plohih priznak: 0`
EVIDENCE: 1–14: `sravneno fajlov: 90; plohih priznak: 0`; 15–29: `sravneno fajlov: 146; plohih priznak: 0` (всего 236); после регресса код не менялся — ЗАКРЫТ

## G5 хэши прежних вариантов не изменились; `null` новых полей в хэш не входит; описание полей полное
CHECK: `python3 -m pytest tests/test_kontr_pr_k46_hesh.py tests/test_kontr_pr_k44_hesh.py tests/test_kontr_pr_variant.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `105 passed` — хэш каждого варианта кругов 1–29 (≥ 450) равен записанному в `KRUG_<N>.csv`; `null` `ili` и блока `shok` в хэш не входит, 15 разных значений — 15 разных хэшей; ошибки загрузки (16 по `shok`, 12 по `ili`, 9 несовместимостей `vchera_*`) — ЗАКРЫТ

## G6 честность: порча баров после момента решения, будущих дней и чужих бумаг не меняет сигнал (контроль значимости — порча до момента решения меняет)
CHECK: `python3 -m pytest tests/test_kontr_pr_k46_chestnost.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `60 passed` — `shok`: порча баров после b (18 зёрен × b), порча баров 6…11 и следующих дней — вход прежний (5 зёрен × 2 исполнения), порча чужой бумаги после бара 5 — число сигналов и вход A прежние; `vchera_*`: порча дня D и будущих дней (10 зёрен), баров после открытия; `ili`: порча после открытия; контроли: бар 3 в окне, закрытие бара 5, закрытие D−1, бар 5 чужой бумаги — результат меняют — ЗАКРЫТ

## G7 пробные прогоны на данных разработки (временные JSON, по одному на поле; только числа сделок S1 / S2)
CHECK: `PYTHONPATH=. python3 <scratchpad>/k46/probe_schet.py`
EXPECT: сделок > 0 по каждому полю
EVIDENCE: (27.03.2015–30.12.2021; «закрытие t» = «следующий бар») `shok` 5,0/3,0 `maks_signalov` 1 — 1733 / 5059; `shok` 4,0/2,5 `maks_signalov` 3 — 4273 / 11782; `vchera_z`/`vchera_polosa` 2,5/2,5 — 859 / 1336; 2,0/2,0 — 1387 / 1744; `ili` (AH09) — 93 / 180 — ЗАКРЫТ

## G8 DVIZHOK.md, «Дополнение K46»
CHECK: `grep -n "Дополнение K46" docs/plany/kontr/pravila/DVIZHOK.md`
EXPECT: раздел есть; `test_opisanie_polej_polnoe_i_v_dokumente` passed
EVIDENCE: раздел есть; тест passed (в G3 и G5) — ЗАКРЫТ

## G9 владение и размер файлов
CHECK: `git status --short`; `wc -l` изменённых `.py`
EXPECT: только файлы владения K46; каждый ≤ 500 строк
EVIDENCE: изменены `razryv_otkr.py` (247), `variant.py` (500, не вырос: поле блока добавлено, одна строка слита), `variant_proverki.py` (50), `vnutridnevnye.py` (150), `pokazateli_schet.py` (250), `DVIZHOK.md`; новые `shok.py` (127), `vchera_sila.py` (57), `ili.py` (47), `tests/kontr_pr_k46.py` (150), `tests/test_kontr_pr_k46_*.py` (6 файлов ≤ 147 строк), `GATES_K46.md` — ЗАКРЫТ

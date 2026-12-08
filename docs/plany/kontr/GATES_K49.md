# GATES K49 — движок круга 33: `ves.po_sile`, `razryv_otkr.uderzhanie_dnej`, `razryv_otkr.vtoroj_den` (08.12.2026)

Задание: `docs/plany/kontr/zadaniya/K49_K15_33.md` (форма — K48/K47/K46/K44). Контракт: `KARTOCHKA_33.md`, «Определение новых полей». Не коммитить. Гейты записаны до первой правки кода; EVIDENCE — после прогона.

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k49_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `208 passed` (`_po_sile` 43, `_uderzhanie` 32, `_vtoroj_den` 32, `_pokazateli` 5, `_chestnost` 67, `_hesh` 7, `_mutanty` 22) — ЗАКРЫТ

## G2 мутанты падают (≥ 2 на поле; обязательные: `po_sile` — σ по окну с днём D, без ограничения сверху; `uderzhanie_dnej` — выход по U при открытии за целью, выход на закрытии D+n−1; `vtoroj_den` — условие по закрытию D+1, цепочка третьего дня)
CHECK: `python3 -m pytest tests/test_kontr_pr_k49_mutanty.py -v -p no:cacheprovider`
EXPECT: все passed (мутант пойман)
EVIDENCE: `22 passed`: `po_sile` 7 (σ с днём D, без потолка, без нижней границы 1, граница `stupen` строгая, стороны порогов перепутаны, порог блока вместо стороны, размер не умножает комиссию) + `uderzhanie_dnej` 5 (выход по U при открытии за целью, выход на закрытии D+n−1, цель не с первого бара, дни после D+1 не проверяются, сигналы при открытой позиции исполняются) + `vtoroj_den` 8 (условие по закрытию D+1, цепочка третьего дня, цель дня D не учитывается, открытие за целью не отменяет сделку, граница нестрогая, своя сделка D+1 дублируется, `tolko` как `dobavit`, запрет коротких игнорируется) + 2 контроля настоящего кода — ЗАКРЫТ

## G3 весь набор `test_kontr_pr_*` (было 4405 passed)
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider -W ignore`
EXPECT: 0 failed (красные — по имени и причине)
EVIDENCE: собрано 4613 (= 4405 + 208), прогон с `-x -q -q`: вывод без F/Error, остановки нет (итоговой строки при `-q -q` нет; число — из `--collect-only`). Попутно: при первой правке `ves.py` три прежних мутанта K39 (`test_mutant_oshibok_ves_lovitsya`) падали — искали текст `r.mnozhitel > 1,` и `r.mnozhitel * m <= RUKAVOV …`; причина в моём коде — строки восстановлены, проверки `po_sile` вынесены в `ves_po_sile.proverit`, тесты не менялись — ЗАКРЫТ

## G4 регресс кругов 1–32 побайтно (двумя половинами параллельно)
CHECK: `sh <scratchpad>/regress.sh 1 16 <tmp>` и `17 32`
EXPECT: `plohih priznak: 0`
EVIDENCE: 1–16: `sravneno fajlov: 108; plohih priznak: 0`; 17–32: `sravneno fajlov: 158; plohih priznak: 0` (всего 266); код после регресса не менялся — ЗАКРЫТ

## G5 хэши прежних вариантов не изменились; `null` новых полей (`ves.po_sile`, `uderzhanie_dnej`, `vtoroj_den`) в хэш не входит; значения входят; ошибки загрузки
CHECK: `python3 -m pytest tests/test_kontr_pr_k49_hesh.py tests/test_kontr_pr_k48_hesh.py tests/test_kontr_pr_variant.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: хэш каждого варианта кругов 1–32 (≥ 490) равен записанному в таблицах; `null` трёх полей не входит; значения входят (21 разный хэш); `ves` без `mnozhitel` = `mnozhitel` 1; ошибки загрузки (`po_sile` ×9 значений + 9 границ условия 17 + 3 совместимости; `uderzhanie_dnej` ×12 + 2; `vtoroj_den` ×12 + 2) — в G1; все passed — ЗАКРЫТ

## G6 честность: порча баров после момента решения и будущих дней не меняет отбор и размер (контроли — меняет)
CHECK: `python3 -m pytest tests/test_kontr_pr_k49_chestnost.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `67 passed` — 5 сценариев (`po_sile` `maks` / `stupen`, `uderzhanie` 1 / 2, `vtoroj_den`) × 2 исполнения × 5 зёрен порчи (с бара f + 2 дня D и все следующие дни) + сделка второго дня × 2 × 5 (порча D+1 после первого бара); контроли (открытие дня D, история σ, цель дня D, дни удержания) — результат меняется — ЗАКРЫТ

## G7 показатели общего кода верны для сделки длиннее дня (экспозиция, число сделок, дневной ряд, дивиденд внутри удержания)
CHECK: `python3 -m pytest tests/test_kontr_pr_k49_uderzhanie.py tests/test_kontr_pr_k49_pokazateli.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `37 passed`: экспозиция по барам (D — 12/12, D+1 — 11/12), дневной ряд (D: ln(97/VN) − комиссия; D+1: ln(97,5/97) − комиссия), одна строка массива сделок на два дня, дивиденд в баре отсечки (длинная +, короткая −: gross с дивидендом − без = s·ln(1+x)). **Найдено (вне владения, не обходил):** `metriki.metriki_bumagi` считает `sdelok_v_god` как число серий подряд идущих дней с позицией — сделки соседних дней (блок в D и второй день в D+1 при `dobavit`) дают один вход; число сделок по строкам массива (`sdelok_vsego`) верное. Зафиксировано тестом и в `DVIZHOK.md` — ЗАКРЫТ (с замечанием в отчёт)

## G8 пробный прогон на данных разработки (временные словари; только числа сделок S1 / S2 по вариантам AK01–AK12; для AK06, AK07 — перешедших через ночь; для AK08, AK09 — второго дня)
CHECK: `PYTHONPATH=. python3 <scratchpad>/k49/probe_schet.py`
EXPECT: числа сделок по каждому варианту
EVIDENCE: (27.03.2015–30.12.2021; оба исполнения дают одно и то же; S1 / S2) база AJ03 + запрет 68 / 63; AK01, AK02 — 68 / 63; AK03, AK04, AK05 — 68 / 63; AK06, AK07 — 67 / 62, перешли через ночь 13 / 13; AK08 — 80 / 75, второго дня 12 / 12; AK09 — 12 / 12 (меньше 50 — «мало сделок»); AK10 — 62 / 59; AK11 — 64 / 59; AK12 — 68 / 63 — ЗАКРЫТ

## G9 `DVIZHOK.md`, «Дополнение K49»; описание полей полно
CHECK: `grep -n "Дополнение K49" docs/plany/kontr/pravila/DVIZHOK.md`; `test_opisanie_polej_polnoe_i_v_dokumente`
EXPECT: раздел есть; тест passed
EVIDENCE: раздел есть; тест passed (в G5) — ЗАКРЫТ

## G10 владение и размер файлов
CHECK: `git status --short`; `wc -l` изменённых `.py`
EXPECT: только файлы владения K49; каждый ≤ 500 строк
EVIDENCE: изменены `razryv_otkr.py` (291), `vnutridnevnye.py` (153), `ves.py` (62), `variant_proverki.py` (58), `DVIZHOK.md`; `variant.py` не менялся (500); новые `ves_po_sile.py` (89), `uderzhanie.py` (37), `vtoroj_den.py` (65), `tests/kontr_pr_k49.py` (70), `tests/test_kontr_pr_k49_*.py` (7 файлов ≤ 209), `GATES_K49.md`; `moex_volatility/kontr/out/` в статусе — не мой — ЗАКРЫТ

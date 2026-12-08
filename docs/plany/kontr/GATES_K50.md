# GATES K50 — движок круга 34: `razryv_otkr.maks_signalov_storony`, `razryv_otkr.cel_storon`, `razryv_otkr.povtor`; `vtoroj_den` вместе с `ves.mnozhitel` (08.12.2026)

Задание: `docs/plany/kontr/zadaniya/K50_K15_34.md` (форма — K49/K48/K47/K46/K44). Контракт: `KARTOCHKA_34.md`, «Определение новых полей». Не коммитить. Гейты записаны до первой правки кода; EVIDENCE — после прогона.

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k50_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `166 passed` (`_odin_storony` 10, `_cel_storon` 7, `_povtor` 12, `_ves_vtoroj_den` 10, `_oshibki` 50, `_hesh` 7, `_chestnost` 54, `_mutanty` 16) — ЗАКРЫТ

## G2 мутанты падают (≥ 2 на поле; обязательные: `maks_signalov_storony` — счёт по обеим сторонам, счёт после запрета; `cel_storon` — стороны перепутаны; `povtor` — после любого выхода, по high / low вместо close, без запаса баров)
CHECK: `python3 -m pytest tests/test_kontr_pr_k50_mutanty.py -v -p no:cacheprovider`
EXPECT: все passed (мутант пойман)
EVIDENCE: `16 passed` = известные ответы на настоящем коде + 15 мутантов: `maks_signalov_storony` 4 (счёт по обеим сторонам, счёт после запрета — на уровне числа сигналов дня, граница строгая, стороны перепутаны), `cel_storon` 3 (стороны перепутаны, обе по `dlinnye`, поле игнорируется), `povtor` 8 (после любого выхода, по low вместо close у длинной, по high вместо close у короткой, без запаса баров, цепочка не ограничена, цель с бара входа, условие с бара выхода, цена e = 1 по закрытию). Мутант «счёт после запрета» на самих сделках эквивалентен настоящему (запрет одинаков для всех бумаг дня), поэтому проверка — на `odin_storony.chislo` (см. `DVIZHOK.md`) — ЗАКРЫТ

## G3 весь набор `test_kontr_pr_*` (было 4654 passed)
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider -W ignore`
EXPECT: 0 failed (красные — по имени и причине); итоговая строка прогона
EVIDENCE: `4820 passed in 241.19s (0:04:01)` (= 4654 + 166; прежние тесты не менялись, красных нет) — ЗАКРЫТ

## G4 регресс кругов 1–33 побайтно (двумя половинами параллельно)
CHECK: `sh <scratchpad>/regress.sh 1 17 <tmp>` и `18 33`
EXPECT: `plohih priznak: 0`
EVIDENCE: 1–17: `sravneno fajlov: 117; plohih priznak: 0`; 18–33: `sravneno fajlov: 159; plohih priznak: 0` (всего 276); код после регресса не менялся — ЗАКРЫТ

## G5 хэши прежних вариантов не изменились; `null` новых полей в хэш не входит; значения входят; ошибки загрузки
CHECK: `python3 -m pytest tests/test_kontr_pr_k50_hesh.py tests/test_kontr_pr_k49_hesh.py tests/test_kontr_pr_variant.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: хэш каждого варианта кругов 1–33 (≥ 500) равен записанному в таблицах (`test_hesh_variantov_kartochek_1_33_raven_zapisannomu_v_tablicah`); `null` трёх полей не входит (по одному и все сразу); 14 значений (7 × 2 стратегии) входят и различны; ошибки загрузки (значения, замена `maks_signalov`, обязательный `cel`, взаимоисключение трёх, 5 полей прежних кругов, `diapazon`, `ves.po_sile`, лимит `ves.mnozhitel · 2n ≤ 17`) — в `_oshibki` (G1); все passed в G3 — ЗАКРЫТ

## G6 честность: порча баров после момента решения не меняет отбор; для `povtor` — порча баров после входа не меняет факт и цену повторного входа (контроли — меняет)
CHECK: `python3 -m pytest tests/test_kontr_pr_k50_chestnost.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `54 passed`: `maks_signalov_storony` 2 значения n × 2 исполнения × 5 зёрен порчи (бары дня D с номера 2 и все следующие дни; сделки дня D те же), `cel_storon` 2 стороны × 2 × 5, `povtor` 2 × 5 (бар входа 74 + e, цена 96,0); контроли: открытие дня D (число сигналов стороны), открытие дня D (цена входа), закрытие бара решения повтора, цель блока — результат меняется — ЗАКРЫТ

## G7 `vtoroj_den` вместе с `ves.mnozhitel`: размер сделки второго дня × `mnozhitel`
CHECK: `python3 -m pytest tests/test_kontr_pr_k50_ves_vtoroj_den.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `10 passed`: `mnozhitel` 1,55 / 1,7 / 1,8 / 2,2 × `dobavit` / `tolko` — позиция, доход, комиссия и столбцы дохода и комиссии сделок × m, позиция второго дня = m; загрузка AL02 (1,7 / 1,55), AL03 (2,2 / 1,8) при `maks_signalov` 5. Правки движка не потребовалось. Замечание о худшем случае экспозиции (до 2·5·2,2 / 17 = 129 %) — в `DVIZHOK.md` — ЗАКРЫТ

## G8 пробный прогон на данных разработки (временные словари; только числа сделок S1 / S2 по вариантам AL01–AL11; для AL10, AL11 — повторных)
CHECK: `PYTHONPATH=. python3 <scratchpad>/k50/probe_schet.py`
EXPECT: числа сделок по каждому варианту
EVIDENCE: (27.03.2015–30.12.2021; оба исполнения дают одно и то же; S1 / S2) база AJ03 + запрет 68 / 63; AL01 68 / 63; AL02, AL03 80 / 75 (второго дня 12 / 12); AL04 58 / 56; AL05 64 / 59; AL06 68 / 63; AL07, AL08, AL09 68 / 63; AL10 89 / 81 (повторных 21 / 18); AL11 91 / 83 (повторных 23 / 20) — ЗАКРЫТ

## G9 `DVIZHOK.md`, «Дополнение K50»; описание полей полно
CHECK: `grep -n "Дополнение K50" docs/plany/kontr/pravila/DVIZHOK.md`; `test_opisanie_polej_polnoe_i_v_dokumente`
EXPECT: раздел есть; тест passed
EVIDENCE: раздел есть; `test_opisanie_polej_polnoe_i_v_dokumente` passed (в G3) — ЗАКРЫТ

## G10 владение и размер файлов
CHECK: `git status --short`; `wc -l` изменённых `.py`
EXPECT: только файлы владения K50; каждый ≤ 500 строк
EVIDENCE: изменены `razryv_otkr.py` (307), `ves.py` (64), `variant_proverki.py` (58), `DVIZHOK.md`; `variant.py` не менялся (500); новые `odin_storony.py` (76), `povtor.py` (52), `tests/kontr_pr_k50.py` (75), `tests/test_kontr_pr_k50_*.py` (8 файлов ≤ 159), `GATES_K50.md`; `moex_volatility/kontr/out/` в статусе — не мой — ЗАКРЫТ

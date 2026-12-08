# GATES K48 — движок круга 32: `razryv_otkr.zapret_korotkih`, `.porog_storon`, `.filtr_dlinnyh`, `sila = diapazon` (08.12.2026)

Задание: `docs/plany/kontr/zadaniya/K48_K15_32.md` (форма — K47/K46/K44). Контракт: `KARTOCHKA_32.md`, «Определение новых полей». Не коммитить. Гейты записаны до первой правки кода; EVIDENCE — после прогона.

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k48_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `255 passed` (`_zapret` 20, `_storony` 14, `_diapazon` 41, `_chestnost` 92, `_hesh` 61, `_mutanty` 27) — ЗАКРЫТ

## G2 мутанты падают (≥ 2 на поле; обязательные: `zapret_korotkih` конец периода не включён, `filtr_dlinnyh` окно включает день D и фильтр на обе стороны, `diapazon` окно включает день D)
CHECK: `python3 -m pytest tests/test_kontr_pr_k48_mutanty.py -v -p no:cacheprovider`
EXPECT: все passed (мутант пойман)
EVIDENCE: `27 passed`: `zapret_korotkih` 5 (конец периода не включён, начало не включено, сдвиг на день, не применяется, отбираются длинные вместо коротких) + `porog_storon` 3 (стороны перепутаны, `porog` блока не заменяется, порог `ili` не заменяется) + `filtr_dlinnyh` 7 (trend: окно включает день D, окно сдвинуто назад, нестрогое сравнение; rynok: «ниже» вместо «выше»; допуск: фильтр на обе стороны, на продажи вместо покупок, не применяется) + `diapazon` 8 (окно включает день D — максимум и минимум, окно сдвинуто назад, граница нестрогая, стороны перепутаны, σ по окну диапазона, порог 0 требует σ, размер без модуля) + 4 контроля настоящего модуля — ЗАКРЫТ

## G3 весь набор `test_kontr_pr_*` (было 4107 passed)
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider -W ignore`
EXPECT: 0 failed (красные — по имени и причине)
EVIDENCE: `4362 passed in 219.58s` (4107 + 255), 0 failed. Попутно: при первой правке импорта `razryv_otkr.py` 14 прежних мутантов K47 падали (ищут текст `from . import ili`); причина в моём коде — строка импорта восстановлена, новые модули подключены отдельной строкой, тесты не менялись — ЗАКРЫТ

## G4 регресс кругов 1–31 побайтно (двумя половинами параллельно)
CHECK: `sh <scratchpad>/regress.sh 1 15 <tmp>` и `16 31`
EXPECT: `plohih priznak: 0`
EVIDENCE: 1–15: `sravneno fajlov: 99; plohih priznak: 0`; 16–31: `sravneno fajlov: 157; plohih priznak: 0` (всего 256); код после регресса не менялся — ЗАКРЫТ

## G5 хэши прежних вариантов не изменились; `null` новых полей в хэш не входит; хэш файла фактов — только при `zapret_korotkih = true`; ошибки загрузки
CHECK: `python3 -m pytest tests/test_kontr_pr_k48_hesh.py tests/test_kontr_pr_k47_hesh.py tests/test_kontr_pr_variant.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: хэш каждого варианта кругов 1–31 (≥ 480) равен записанному в таблицах; `null` трёх полей не входит; значения входят (15 разных хэшей); файл фактов меняется — хэш с `true` меняется, с `null` нет; ошибки загрузки (несовместимости ×21, `diapazon` ×16 + S2, значения ×11) — в G1/G3 — ЗАКРЫТ

## G6 честность: порча баров после момента решения и будущих дней отбор не меняет (контроли — меняет)
CHECK: `python3 -m pytest tests/test_kontr_pr_k48_chestnost.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `92 passed` — 9 сценариев (запрет: длинная / короткая вне периода / в периоде; порог сторон: покупка и продажа; `trend`; `rynok`; `diapazon` продажа и покупка) × 2 исполнения × 5 зёрен порчи (баров со второго бара дня D) и будущие дни; контроли (дата, порог стороны, история, индекс, диапазон, цена первого бара — результат меняется); сигнал `diapazon` при будущих днях — ЗАКРЫТ

## G7 пробный прогон на данных разработки (временные JSON; только числа сделок S1 / S2, длинных и коротких, по вариантам AJ01–AJ12; AI02 с полем и без — побайтно равны)
CHECK: `PYTHONPATH=. python3 <scratchpad>/k48/probe_schet.py`
EXPECT: сделок > 0 по каждому варианту (кроме названных «мало сделок»); AI02 с `zapret_korotkih` и без — равны
EVIDENCE: (27.03.2015–30.12.2021; одно и то же при «закрытие t» и «следующий бар»; S1 / S2, в скобках длинные + короткие) AJ01, AJ02 — 93 (47 + 46) / 83 (38 + 45); AJ03 — 68 (22 + 46) / 63 (18 + 45); AJ04 — 136 (22 + 114) / 121 (18 + 103); AJ05 — 161 (47 + 114) / 141 (38 + 103); AJ06 — 80 (12 + 68) / 77 (10 + 67); AJ07 — 87 (41 + 46) / 79 (34 + 45); AJ08 — 79 (33 + 46) / 75 (30 + 45); AJ09 — 99 (53 + 46) / 83; AJ10 — 786 (228 + 558) / 83; AJ11 — 52 (24 + 28) / 83; AJ12 — 70 (43 + 27) / 83. AI02 с полем и без: сделки и все числовые поля результата побайтно равны (e = 0, 1; S1, S2). Меньше 50 сделок: ни у кого (AJ11 S1 — 52, на границе) — ЗАКРЫТ

## G8 `DVIZHOK.md`, «Дополнение K48»; описание полей полно
CHECK: `grep -n "Дополнение K48" docs/plany/kontr/pravila/DVIZHOK.md`; `test_opisanie_polej_polnoe_i_v_dokumente`
EXPECT: раздел есть; тест passed
EVIDENCE: раздел есть; тест passed (в G3) — ЗАКРЫТ

## G9 владение и размер файлов
CHECK: `git status --short`; `wc -l` изменённых `.py`
EXPECT: только файлы владения K48; каждый ≤ 500 строк
EVIDENCE: изменены `razryv_otkr.py` (278), `vnutridnevnye.py` (152), `variant.py` (500, не вырос), `variant_proverki.py` (56), `DVIZHOK.md`; новые `zapret_korotkih.py` (53), `storony.py` (74), `diapazon.py` (40), `tests/kontr_pr_k48.py` (75), `tests/test_kontr_pr_k48_*.py` (6 файлов ≤ 175), `GATES_K48.md`; `moex_volatility/kontr/out/` в статусе — не мой — ЗАКРЫТ

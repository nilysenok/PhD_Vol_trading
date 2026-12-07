# GATES K42 — движок круга 28: `sila = polosa_doh`, `razryv_otkr.podtverzhdenie` (08.12.2026)

Задание: `docs/plany/kontr/zadaniya/K42_K15_28.md` (форма — `K41_K40c.md`, `K39_K40.md`, `K38`, `K37`). Контракт: `KARTOCHKA_28.md`, «Определение новых полей». Не коммитить. Гейты записаны до первой правки кода; EVIDENCE — после прогона.

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k42_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `98 passed` (`_doh` 15, `_podtv` 26, `_hesh` 4, `_chestnost` 37, `_mutanty` 16; сумма 98) — ЗАКРЫТ

## G2 мутанты падают (≥ 2 на поле; обязательные: окно включает день D; вход по открытию бара подтверждения)
CHECK: `python3 -m pytest tests/test_kontr_pr_k42_mutanty.py -v -p no:cacheprovider`
EXPECT: все passed (мутант пойман)
EVIDENCE: `16 passed` = `polosa_doh` 7 (окно включает день D, окно на день раньше, ddof 0, плоское окно даёт сигнал, граница включена, стороны перепутаны, логарифм вместо простой доходности) + g-логарифм в `razryv_otkr` 1 + `podtverzhdenie` 6 (вход по открытию бара подтверждения при e = 0 и при e = 1, цель в баре подтверждения / сигнала не отменяет, сторона подтверждения перепутана, равенство подтверждает) + 2 теста «настоящий даёт ожидаемое» — ЗАКРЫТ

## G3 весь набор `test_kontr_pr_*` (было 3292 passed)
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider -W ignore`
EXPECT: 0 failed
EVIDENCE: `1 failed, 3389 passed in 315.22s` (3292 + 98 новых = 3390). Красный: `tests/test_kontr_pr_k28_oshibki.py::test_sila_s1_tolko_z_s2_tolko_polosa` — прежний тест утверждает, что S2 с `sila = z` — ошибка загрузки; допуск S2 `z` нужен для AF01–AF04 (карточка 28), правка в рамках листа по заданию. Прежние тесты не правлены — решение дирижёру (см. отчёт). Мутантный `test_mutant_vhod_po_otkrytiyu_pri_sleduyushchem_bare` (искал текст строки `ie = f if e == 0 else f + 1`) после первой версии правки падал — строка в движке сохранена, тест зелёный — НЕ ЗАКРЫТ (один красный выше)

## G4 регресс кругов 1–27 побайтно (двумя половинами параллельно; повторён после последней правки движка)
CHECK: `sh <scratchpad>/regress.sh 1 14 …/reg42a` и `15 27 …/reg42b`
EXPECT: `plohih priznak: 0`
EVIDENCE: 1–14: `sravneno fajlov: 90; plohih priznak: 0`; 15–27: `sravneno fajlov: 126; plohih priznak: 0` (всего 216) — ЗАКРЫТ

## G5 хэши прежних вариантов не изменились; `null` новых полей в хэш не входит
CHECK: `python3 -m pytest tests/test_kontr_pr_k42_hesh.py tests/test_kontr_pr_k41_hesh.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: в полном прогоне G3 все passed; `k42_hesh` — хэш вариантов карточек 1–27 (≥ 430) равен записанному в `KRUG_<N>.csv`; `podtverzhdenie = null` в хэш не входит, `true` и `polosa_doh` меняют — ЗАКРЫТ

## G6 честность: порча баров после момента решения не меняет сигнал
CHECK: `python3 -m pytest tests/test_kontr_pr_k42_chestnost.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: passed в G1/G3 (порча баров 1…11 дня D и следующих дней — сигнал `polosa_doh` дня D тот же, 5 зёрен × 3 открытия; порча после бара подтверждения (e = 0) / после открытия бара входа (e = 1) — бар и цена входа те же, 5 зёрен × 2 × 2 стороны; контроли: порча закрытия D−1 и закрытия бара подтверждения решение меняет) — ЗАКРЫТ

## G7 варианты AF01–AF04 (S2 `sila = z`, `cel` 1,0 и / или `vyhod_vremya`) допустимы существующим движком (временный JSON, без правок)
CHECK: пробная загрузка `probe_load.py` до правки; затем пробный счёт `probe_schet.py` после
EXPECT: загрузка без ошибки; сделок S2 > 0
EVIDENCE: **НЕТ, не допустимы**: до правки все четыре дают `S2.razryv_otkr.sila: 'z' (у S1 только z, у S2 только polosa или polosa_razryva)`. Правка: `SILA_SID["S2"]` + `z` (`razryv_otkr.py`), тест `test_kontr_pr_k42_doh.py::test_s2_sila_z_dopustima_dlya_ae_tipa_vhoda`. После правки счёт на разработке: сделок S2 — 79 (`cel` 1,0), 79 (`cel` 0,5, 12:00), 79 (`cel` 1,0, 14:00), 66 (`okno` 60) — ЗАКРЫТ (с отступлением: правка допуска и красный прежний тест — G3)

## G8 пробные прогоны на данных разработки (по одному JSON на поле)
CHECK: `PYTHONPATH=. python3 <scratchpad>/k42/probe_schet.py <scratchpad>/k42/probe` (`pokazateli_schet.schitat_variant`, разработка, «закрытие t», `maks_signalov` 5)
EXPECT: сделок > 0; для `polosa_doh` 20 / 2,0 — число сделок, общих с S1 AC01
EVIDENCE: S1 AC01 — 79 сделок; `polosa_doh` 20 / 2,0 (S2) — 83 сделки, общих с S1 AC01 — 64 (сделка = бумага, время входа, сторона); `podtverzhdenie` (S1 `z` 20 / 2,0 и S2 `polosa_doh` 20 / 2,0): S1 10, S2 17 сделок; общих с S1 AC01 0 (вход сдвинут на бар) — ЗАКРЫТ

## G9 DVIZHOK.md, «Дополнение K42»; полнота описания полей
CHECK: `grep -n "Дополнение K42" docs/plany/kontr/pravila/DVIZHOK.md`; `python3 -m pytest tests/test_kontr_pr_variant.py tests/test_kontr_pr_k41_hesh.py tests/test_kontr_pr_k42_hesh.py -q -p no:cacheprovider`
EXPECT: раздел есть; passed
EVIDENCE: раздел есть; `test_opisanie_poley_polnoe` (K42) и прежние — passed в G3 — ЗАКРЫТ

## G10 владение и размер файлов
CHECK: `git status --short`; `wc -l` изменённых `.py`
EXPECT: только файлы владения K42; каждый ≤ 500 строк (`variant.py` не растёт)
EVIDENCE: изменены `razryv_otkr.py` (219), `variant_proverki.py` (50), `DVIZHOK.md`; новые `polosa_doh.py` (20), `podtverzhdenie.py` (19), `tests/kontr_pr_k42.py` (81), `tests/test_kontr_pr_k42_*.py` (5 файлов ≤ 105 строк), `GATES_K42.md`; `variant.py` не тронут (500); `moex_volatility/kontr/out/` в статусе — было до листа — ЗАКРЫТ

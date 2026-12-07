# GATES K41 — движок круга 27: `razryv_otkr.vnutri`, `sila = polosa_10m`, `maks_pozicij`, `ves` для дневных (07.12.2026)

Задание: `docs/plany/kontr/zadaniya/K41_K40c.md` (форма — `K39_K40.md`, `K38`, `K37`). Контракт: `KARTOCHKA_27.md`, «Определение новых полей». Не коммитить. Гейты записаны до первой правки кода; EVIDENCE — после прогона.

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k41_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `89 passed` (`_pozicij` 17, `_polosa` 27, `_hesh` 4, `_chestnost` 14, `_mutanty` 27) — ЗАКРЫТ

## G2 мутанты падают (≥ 2 на поле: vnutri, polosa_10m, maks_pozicij)
CHECK: `python3 -m pytest tests/test_kontr_pr_k41_mutanty.py -v -p no:cacheprovider`
EXPECT: все passed (мутант пойман)
EVIDENCE: `27 passed` = 12 мутантов `maks_pozicij` (слабые первыми, сила со знаком, место не освобождается, выход в день D освобождает, нет имени при равной силе, решение в день входа, выход без сдвига при e = 1, доход / комиссия / позиция отклонённой остаются, сделка в списке, m + 1) + 5 мутантов `vnutri` (граница строгая, «сегодня» вместо «вчера», не применяется, только длинная, без σ) + 7 мутантов `polosa_10m` (окно с баром дня D, ddof 0, граница включена, нехватка на бар, плоское окно с сигналом, стороны перепутаны, окно на день раньше) + 3 теста «настоящий даёт ожидаемое» — ЗАКРЫТ

## G3 весь набор `test_kontr_pr_*` зелёный (было 3146 passed)
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider -W ignore`
EXPECT: 0 failed (чужие красные K40c — назвать)
EVIDENCE: `3246 passed in 324.43s` (в том числе тесты K40c, появившиеся к моменту прогона; красных нет) — ЗАКРЫТ

## G4 регресс кругов 1–26 побайтно
CHECK: `sh <scratchpad>/regress.sh 1 13 …/reg41a` и `14 26 …/reg41b` параллельно
EXPECT: `plohih priznak: 0`
EVIDENCE: 1–13: `sravneno fajlov: 81; plohih priznak: 0`; 14–26: `sravneno fajlov: 125; plohih priznak: 0` (всего 206) — ЗАКРЫТ

## G5 хэши прежних вариантов не изменились; `null` новых полей в хэш не входит
CHECK: `python3 -m pytest tests/test_kontr_pr_k41_hesh.py tests/test_kontr_pr_k39_hesh.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: в полном прогоне G3 все passed; `k41_hesh` — хэш вариантов карточек 1–26 (≥ 420) равен записанному в `KRUG_<N>.csv`; `maks_pozicij` и `vnutri` при `null` в хэш не входят, при значении меняют — ЗАКРЫТ

## G6 честность: порча будущих баров и чужих бумаг после момента решения не меняет отбор
CHECK: `python3 -m pytest tests/test_kontr_pr_k41_chestnost.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `14 passed` (порча баров после 101 у всех / у чужих / у претендентов — допущенные те же; контроль: порча бара решения чужой бумаги отбор меняет; сила читает только бар решения; `vnutri` и `polosa_10m` не читают баров после дня D / первого бара D) — ЗАКРЫТ

## G7 `maks_pozicij`: отбор одинаков при `zakrytie_t` и `otkrytie_t1`; порядок бумаг не влияет; общие пути
CHECK: `python3 -m pytest tests/test_kontr_pr_k41_pozicij.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `17 passed` (оба исполнения — те же допущенные при выходе по `max_bar`; порядок бумаг и равная сила по имени; допущенные бумаги — ряды побайтно как без предела; общий бар и дивиденд — прямой тест `primenit`; `ves` × 3,4 для дневных; общий путь — `pokazateli_schet._baru` / `barnye_ryady`, дальше срезы, «без лучших дней», ворота читают готовые ряды) — ЗАКРЫТ

## G8 пробные прогоны на данных разработки (по одному JSON на поле; I06 с `maks_pozicij` 5)
CHECK: `krug --karta 99 --varianty <probe41>` (временные JSON из scratchpad)
EXPECT: сделок > 0; сделок I06 с пределом ≤ без предела
EVIDENCE: ZZ41A (`vnutri` 1,0 у S2): сделок S1 / S2 = 79 / 29; ZZ41B (`polosa_10m` окно 39, порог 3,0): 79 / 2950; ZZ41C (I06 без предела): 217 / 217; ZZ41D (I06 `maks_pozicij` 5): 212 / 212 (212 ≤ 217); ZZ41E (то же с `ves` 3,4): 212 / 212 — ЗАКРЫТ

## G9 DVIZHOK.md, «Дополнение K41»; полнота описания полей
CHECK: `grep -n "Дополнение K41" docs/plany/kontr/pravila/DVIZHOK.md`; `python3 -m pytest tests/test_kontr_pr_variant.py -q -p no:cacheprovider`
EXPECT: раздел есть; passed
EVIDENCE: раздел есть; `test_kontr_pr_variant.py`, `test_kontr_a2_varianty.py`, `k39_*`, `k41_*` — `163 passed, 1 skipped` — ЗАКРЫТ

## G10 владение и размер файлов
CHECK: `git status --short`; `wc -l` изменённых `.py`
EXPECT: только файлы владения K41; каждый ≤ 500 строк
EVIDENCE: изменены `razryv_otkr.py` (205), `pokazateli_schet.py` (250), `variant.py` (500), `variant_proverki.py` (50), `ves.py` (55), `DVIZHOK.md`; новые `maks_pozicij.py` (105), `polosa_10m.py` (25), `tests/kontr_pr_k41.py`, `tests/test_kontr_pr_k41_*.py` (5 файлов ≤ 178 строк); `paket*.py`, `para*.py`, `PARA_*`, `PAKET_AC01*`, `test_kontr_pr_k40_*` в статусе — правки K40c, не мои — ЗАКРЫТ

# GATES K36 — движок круга 23: `razryv_otkr.maks`, `razryv_otkr.stop`, `dop.ibs`, `dop.shirota` (07.12.2026)

Задание: `docs/plany/kontr/zadaniya/K36_krug23_dvizhok.md` (форма — `K35_krug22_dvizhok.md`). Контракт: `KARTOCHKA_23.md`, «Определение новых полей». Не коммитить. Гейты записаны до первой правки кода; EVIDENCE — после прогона.

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k36_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `108 passed` (`_maks` 14, `_stop` 16, `_ibs` 14, `_shirota` 11, `_hesh` 3, `_oshibki` 21, `_chestnost` 6, `_mutanty` 23) — ЗАКРЫТ

## G2 мутанты падают (≥ 2 на поле: maks, stop, ibs, shirota)
CHECK: `python3 -m pytest tests/test_kontr_pr_k36_mutanty.py -v -p no:cacheprovider` — тест утверждает, что результат известного ответа на мутанте (текстовая подмена модуля) отличается от правильного
EXPECT: все passed (мутант пойман)
EVIDENCE: 23 passed = 22 мутанта пойманы + проверка числа: maks 6 (длинная без maks, короткая без maks, граница длинной строгая, граница короткой строгая, знак полосы, полоса без верхней границы), stop 6 (остановка в баре входа, знак уровня, уровень без размера разрыва, цель раньше остановки, цена при разрыве через уровень, короткая ловит по low), ibs 4 (граница длинной строгая, граница короткой строгая, зеркало потеряно, H = L как нижняя граница), shirota 6 (знаменатель — все бумаги, бар позже t у чужой бумаги, верхняя граница строгая, нижняя граница строгая, минимум 9 бумаг, короткая по доле «вниз») — ЗАКРЫТ

## G3 весь набор `test_kontr_pr_*` зелёный
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider`
EXPECT: 0 failed, кроме прежних красных не моих (названы поимённо в отчёте)
EVIDENCE: `3 failed, 2692 passed` (276 с). Красные: `test_kontr_pr_k25_oshibki.py::test_hesh_kartochek_bez_rang_raven_prezhnemu` (прежний, эталон `hesh_do_k25` берёт `asdict(v)` и не знает ключей `obem_z`, теперь и `ibs`, `shirota`, `maks`, `stop` — тот же класс, что в K35; реальные хэши прежних вариантов не менялись, G5); `test_kontr_pr_k31_paket.py::test_povtor_pobajtno` (лист K32b правил `paket*.py` во время прогона; повторный запуск файла — зелёный); `test_kontr_pr_variant.py::test_opisanie_polej_polnoe_i_v_dokumente` (в DVIZHOK.md не хватало полных имён `dop.shirota.*`; исправлено, повторный запуск — зелёный). `test_semejstva_sovpadayut_s_otcheta_po_44_otkrytym` в прогоне зелёный (K32b) — ЗАКРЫТ с оговоркой: прежний k25-тест красный не по моей правке, прогон не повторялся целиком после правки DVIZHOK (повтор: `test_kontr_pr_variant.py`, `test_kontr_pr_k31_paket.py` — 51 passed)

## G4 регресс кругов 1–22 побайтно
CHECK: `sh <scratchpad>/regress.sh 1 22 <scratchpad>/reg36b`
EXPECT: `plohih priznak: 0`
EVIDENCE: `sravneno fajlov: 166; plohih priznak: 0` — ЗАКРЫТ

## G5 хэши прежних вариантов не изменились; новые поля при `null` в хэш не входят
CHECK: `python3 -m pytest tests/test_kontr_pr_k36_hesh.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `3 passed` (хэш всех вариантов карточек 1–22, 396 вариантов, равен записанному в `KRUG_<N>.csv`; `null` / отсутствие ключа не меняют хэш, значение меняет) — ЗАКРЫТ

## G6 файлы кода ≤ 500 строк
CHECK: `wc -l` по изменённым и новым `.py`
EXPECT: каждый ≤ 500 (`variant.py` не длиннее 500)
EVIDENCE: variant.py 498, signaly.py 310, razryv_otkr.py 134, shirota.py 78, ibs.py 40, variant_proverki.py 34; тесты ≤ 147 — ЗАКРЫТ

## G7 владение
CHECK: `git status --short`
EXPECT: только новые модули, минимальные правки движка, `tests/test_kontr_pr_k36_*.py` и помощник, `DVIZHOK.md`, `GATES_K36.md` (+ чужие файлы K32b и `out/`)
EVIDENCE: мои: `ibs.py`, `shirota.py`, `variant_proverki.py` (новые); правки `razryv_otkr.py`, `signaly.py` (`Istochnik.tikery`, `_fil_dop` — ветка ibs, `_fil_shirota`), `variant.py`; `DVIZHOK.md` (раздел K36 в конце); `tests/kontr_pr_k36.py`, `tests/test_kontr_pr_k36_*.py`; `GATES_K36.md`. Чужое (K32b, V29, не трогал): `paket*.py`, `svod_semejstv.py`, `PAKET_I06*`, `SVOD_SEMEJSTV*`, `SEMEJSTVA_VSEH_22.csv`, `VERIFY_KRUG_22.md`, `test_kontr_pr_k31_*`, `test_kontr_pr_k32b_stavka.py`, `GATES_K32b.md`, `GATES_V29.md`, `out/` — ЗАКРЫТ

## G8 сборка: `python3 -m py_compile` по новым и изменённым `.py`
CHECK: `python3 -m py_compile <файлы>`
EXPECT: код возврата 0
EVIDENCE: `compiled`, код 0 — ЗАКРЫТ

## G9 пробный прогон на разработке (JSON вне репозитория, в scratchpad `probe36`)
CHECK: `python3 -m moex_volatility.kontr.pravila.krug --karta 99 --out <scratchpad>/probe36_out --varianty <scratchpad>/probe36` (ZZ36A `razryv_otkr` z + polosa_razryva с `maks` и `stop`, ZZ36B `dop.ibs`, ZZ36C и ZZ36D `dop.shirota`; с дивидендами, оба исполнения); чисел Шарпа в отчёт не выносить
EXPECT: сценарий отрабатывает, число сделок > 0 у каждого
EVIDENCE: отработал (1,6 / 0,6 / 0,4 / 0,4 с); сделок S1 / S2 (закрытие t): ZZ36A 90 / 258, ZZ36B 1038 / 1032, ZZ36C 357 / 356, ZZ36D 172 / 171; «мало сделок» 0 — ЗАКРЫТ

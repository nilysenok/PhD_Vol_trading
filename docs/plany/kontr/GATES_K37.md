# GATES K37 — движок круга 24: `razryv_otkr.maks_signalov`, `razryv_otkr.otnositelno_indeksa`, `vhod_limit`, `dop.sobytie` (07.12.2026)

Задание: `docs/plany/kontr/zadaniya/K37_K32c.md` (форма — `K36_krug23_dvizhok.md`, `K35_krug22_dvizhok.md`). Контракт: `KARTOCHKA_24.md`, «Определение новых полей». Не коммитить. Гейты записаны до первой правки кода; EVIDENCE — после прогона.

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k37_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `102 passed` (`_maks_signalov` 7, `_otn_indeksa` 12, `_limit` 17, `_sobytie` 8, `_hesh` 3, `_oshibki` 19, `_chestnost` 7, `_mutanty` 29) — ЗАКРЫТ

## G2 мутанты падают (≥ 2 на поле: maks_signalov, otnositelno_indeksa, vhod_limit, sobytie)
CHECK: `python3 -m pytest tests/test_kontr_pr_k37_mutanty.py -v -p no:cacheprovider` — результат известного ответа на мутанте (подмена текста модуля) отличается от правильного
EXPECT: все passed (мутант пойман)
EVIDENCE: `29 passed` = 27 мутантов пойманы + проверка правильных реализаций + проверка числа: maks_signalov 5 (граница строгая, счёт только длинных, короткие считаются при «длинных», короткие торгуют при переполнении, длинные торгуют при переполнении), otnositelno_indeksa 5 (знак не проверяется, g^инд со знаком плюс, σ по цене, закрытие дня D вместо D−1, начало первого бара не сверено), vhod_limit быстрый 6 (знак заявки, цена всегда заявки, выход на баре исполнения, лишний бар заявки, новая заявка пока стоит, касание строгое), vhod_limit медленный 7 (то же + выход по сигналу на баре исполнения), sobytie 4 (конец окна исключён, начало сдвинуто, отсечка до ряда используется, короткая не закрывается) — ЗАКРЫТ

## G3 весь набор `test_kontr_pr_*` зелёный
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider`
EXPECT: 0 failed, кроме красных свода `k32b` / `k31_svod` (лист K32c, названы поимённо в отчёте)
EVIDENCE: `1 failed, 2836 passed` (279 с). Красный: `tests/test_kontr_pr_k31_paket.py::test_schetchiki_728_44` (`len(VOROTA_REESTR.csv) == 47`, в файле 48 строк — после открытия № 48 AA01; не мой, тест пакета/свода — лист K32c); тесты `k32b` / `k31_svod` в этом прогоне зелёные (K32c их уже починил) — ЗАКРЫТ с оговоркой (чужой красный назван)

## G4 регресс кругов 1–23 побайтно
CHECK: `sh <scratchpad>/regress.sh 1 23 <scratchpad>/reg37` (1–12 и 13–23 двумя запусками)
EXPECT: `plohih priznak: 0`
EVIDENCE: 1–12: `sravneno fajlov: 72; plohih priznak: 0`; 13–23: `sravneno fajlov: 104; plohih priznak: 0` (всего 176) — ЗАКРЫТ

## G5 хэши прежних вариантов не изменились; новые поля при `null` в хэш не входят
CHECK: `python3 -m pytest tests/test_kontr_pr_k37_hesh.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `3 passed` (хэш всех вариантов карточек 1–23 равен записанному в `KRUG_<N>.csv`; `null` / отсутствие ключа не меняют хэш, значение меняет) — ЗАКРЫТ

## G6 быстрый и медленный автомат `vhod_limit` совпадают побайтно
CHECK: `python3 -m pytest tests/test_kontr_pr_k37_limit.py -q -p no:cacheprovider -k bystryj`
EXPECT: passed (случайные данные, оба исполнения, все выходы)
EVIDENCE: `1 passed` (260 случайных рядов, x ∈ {0,25; 0,5; 1,0; 1,5}, dnej 1..5, стопы, цели, частичный выход, пауза, `yakor`, `zakr`; сделок > 400; `array_equal` по pos, gross, kom, сделкам) — ЗАКРЫТ

## G7 файлы кода ≤ 500 строк
CHECK: `wc -l` по изменённым и новым `.py`
EXPECT: каждый ≤ 500
EVIDENCE: variant.py 500, avtomat.py 304, signaly.py 319, razryv_otkr.py 171, avtomat_medl.py 191, sobytie.py 54, limit.py 33, razryv_indeks.py 39, variant_proverki.py 39; тесты ≤ 223 — ЗАКРЫТ

## G8 владение
CHECK: `git status --short`
EXPECT: мои файлы (модули, тесты `k37`, `DVIZHOK.md`, `GATES_K37.md`) + чужие K32c и `out/`
EVIDENCE: мои: `limit.py`, `sobytie.py`, `razryv_indeks.py` (новые); правки `razryv_otkr.py`, `avtomat.py`, `avtomat_medl.py`, `signaly.py` (`_fil_sobytie`), `variant.py`, `variant_proverki.py`; `DVIZHOK.md` (раздел K37 в конце); `tests/kontr_pr_k37.py`, `tests/test_kontr_pr_k37_*.py`; `GATES_K37.md`. Чужое (K32c, не трогал): `paket_stavka.py`, `svod_semejstv.py`, `test_kontr_pr_k32b_stavka.py`, `test_kontr_pr_k32c_posle_smeny.py`, `GATES_K32c.md`, `SVOD_SEMEJSTV_23.*`, `SEMEJSTVA_VSEH_23.csv`, `out/` — ЗАКРЫТ

## G9 сборка: `python3 -m py_compile` по новым и изменённым `.py`
CHECK: `python3 -m py_compile <файлы>`
EXPECT: код возврата 0
EVIDENCE: `compiled`, код 0 — ЗАКРЫТ

## G10 пробный прогон на разработке (JSON вне репозитория, в scratchpad `probe37`)
CHECK: `python3 -m moex_volatility.kontr.pravila.krug --karta 99 --out <scratchpad>/probe37_out --varianty <scratchpad>/probe37` (ZZ37A `razryv_otkr` с `maks_signalov` 3 и `otnositelno_indeksa`; ZZ37B I06 + `vhod_limit`; ZZ37C I06 + `dop.sobytie`; ZZ37D цена + `vhod_limit` + `dop.sobytie`; с дивидендами, оба исполнения); чисел Шарпа в отчёт не выносить
EXPECT: сценарий отрабатывает, число сделок > 0 у каждого
EVIDENCE: отработал (1,7 / 1,0 / 0,3 / 0,3 с); сделок S1 / S2: ZZ37A 2 / 12 (флаг «мало сделок» — при `maks_signalov` 3 и порогах 2,0 / 4,0 сигналов мало, для движка не ошибка), ZZ37B 84 / 101, ZZ37C 210 / 210, ZZ37D 144 / 144 — ЗАКРЫТ

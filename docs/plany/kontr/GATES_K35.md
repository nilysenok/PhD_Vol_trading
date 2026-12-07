# GATES K35 — движок круга 22: блоки `impuls`, `lozhnyj_proboj`, поле `dop.obem_z` (07.12.2026)

Задание: `docs/plany/kontr/zadaniya/K35_krug22_dvizhok.md`. Контракт: `KARTOCHKA_22.md`, «Определение новых блоков». Не коммитить. Гейты записаны до первой правки кода; EVIDENCE заполнено после прогона.

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k35_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `151 passed` (файлы `_impuls` 15, `_lozhnyj` 18, `_obem` 10, `_mutanty` 12, `_hesh` 4, `_oshibki` 86, `_chestnost` 6) — ЗАКРЫТ

## G2 мутанты падают (≥ 6; не меньше двух на блок)
CHECK: `python3 -m pytest tests/test_kontr_pr_k35_mutanty.py tests/test_kontr_pr_k35_obem.py::test_mutanty_obem_z -v -p no:cacheprovider` — каждый тест утверждает, что результат известного ответа на мутанте (текстовая подмена модуля) отличается от правильного
EXPECT: все passed (мутант пойман)
EVIDENCE: 15 мутантов пойманы, 13 passed (тест мутанта = тест ловит мутант): impuls — окно с текущим днём, закрытие бара после B, вход в баре сигнала при «следующем баре», знак стороны, уровень с бара входа; lozhnyj_proboj — уровень с текущим днём, открытие за уровнем допускается, `do_vremeni` без границы, вход в баре сигнала при «следующем баре», экстремум без бара сигнала, знак длинной; общий выход (`impuls.vyhod_dnya`) у ложного пробоя; obem_z — бар t в окне, нет защиты от σ = 0, нулевой объём как ln 1, условие не для коротких — ЗАКРЫТ

## G3 весь набор `test_kontr_pr_*` зелёный
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider`
EXPECT: 2363 + новые passed, 0 failed
EVIDENCE: `3 failed, 2532 passed`. Упали ПРЕЖНИЕ тесты (не правились): `test_kontr_pr_dannye_stavka.py::test_na_2022_plus_pobitno_ravna_prezhnej`, `::test_ravenstvo_ne_zavisit_ot_dat_do_2022` — ставка 2022+ изменена параллельным листом K32a (`stavka_razrabotka.py`, не мой файл); `test_kontr_pr_k25_oshibki.py::test_hesh_kartochek_bez_rang_raven_prezhnemu` — его эталон `hesh_do_k25` берёт `asdict(v)` и не знает нового ключа `dop.obem_z = null`; реальный хэш прежних вариантов не изменился (G4, G8) — НЕ ЗАКРЫТ (3 прежних красных, причины названы)

## G4 регресс кругов 1–21 побайтно
CHECK: `sh <scratchpad>/regress.sh 1 21 <scratchpad>/reg35`
EXPECT: `plohih priznak: 0`
EVIDENCE: `sravneno fajlov: 156; plohih priznak: 0` — ЗАКРЫТ

## G5 пробный прогон на разработке (JSON вне репозитория, в scratchpad), по одному варианту каждого блока
CHECK: `python3 -m moex_volatility.kontr.pravila.krug --karta 99 --out <scratchpad>/probe35_out --varianty <scratchpad>/probe35` (карточка и варианты ZZ35A impuls, ZZ35B lozhnyj_proboj, ZZ35C dop.obem_z, ZZ35D lozhnyj_proboj длинные с дивидендами; оба определения, оба исполнения, `bez_luchshih_dnej` 3); чисел Шарпа в отчёт не выносить
EXPECT: сценарий отрабатывает, число сделок > 0 у каждого
EVIDENCE: отработал без ошибок (1,6 / 5,8 / 0,5 / 3,3 с на вариант); сделок S1 / S2 (с дивидендами): ZZ35A 1698 / 1538, ZZ35B 11456 / 2621, ZZ35C 823 / 822, ZZ35D 2545 / 741; «мало сделок» 0 — ЗАКРЫТ

## G6 файлы кода ≤ 500 строк
CHECK: `wc -l` по изменённым и новым `.py`
EXPECT: каждый ≤ 500
EVIDENCE: variant.py 500, pokazateli_schet.py 236, signaly.py 294, vnutridnevnye.py 148, impuls.py 106, lozhnyj_proboj.py 108, obem_z.py 45; тесты ≤ 158 — ЗАКРЫТ

## G7 владение
CHECK: `git status --short`
EXPECT: только новые модули, минимальные правки движка, `tests/test_kontr_pr_k35_*.py` и помощник, `DVIZHOK.md`, `GATES_K35.md` (+ чужие файлы K32a и `out/`)
EVIDENCE: мои файлы: `impuls.py`, `lozhnyj_proboj.py`, `obem_z.py` (новые); правки `variant.py`, `vnutridnevnye.py`, `signaly.py`, `pokazateli_schet.py` (цикл блоков — единственная добавленная строка импорта и кортеж), `DVIZHOK.md` (раздел K35 в конце); тесты `tests/kontr_pr_k35.py`, `tests/test_kontr_pr_k35_*.py`. Чужое (K32a, не трогал): `DANNYE.md`, `stavka_razrabotka.py`, `stavka_klyuchevaya.py`, `vorota.py`, `vorota_stavka.py`, `GATES_K32a.md`, `test_kontr_pr_k32a_*.py`, `VOROTA_STAVKA.csv`, `PROSMOTRY.csv` — ЗАКРЫТ

## G8 регресс хэшей прежних вариантов
CHECK: `python3 -m pytest tests/test_kontr_pr_k35_hesh.py -q -p no:cacheprovider`
EXPECT: хэш каждого варианта кругов 1–21 (кроме сборок K29) равен записанному в `KRUG_N.csv`; `obem_z = null` и нулевые блоки в хэш не входят; passed
EVIDENCE: `4 passed` — ЗАКРЫТ

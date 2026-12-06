# GATES — лист Ц2а (описание варианта, события входа, ядро исполнения), kodir, 06.12.2026

Основание: `docs/plany/diap/zadaniya/C1_C2_C3_dvizhok.md`, `C_KONTRAKT.md` (v1). Данные: только синтетика. Скрипты проверки (замер, счётчик, мутации) — в каталоге сессии `…/scratchpad/` (`schetchik_c2a.py`, `skorost_c2a.py`, `mutacii_c2a.py`, `mut_tochechno.py`).

## G1 — файлы владения есть; файл ≤ 500 строк; функция ≤ 60 строк
CHECK: python3 scratchpad/schetchik_c2a.py
EXPECT: шесть файлов, максимум строк ≤ 500, максимум длины функции ≤ 60, код возврата 0
EVIDENCE: c_variant.py 190 строк (макс. функция `_pole` 26); c_signaly.py 132 (`_sobytiya_s5` 23); c_ispolnenie.py 327 (`_sobrat` 28); test_c_variant.py 148; test_c_signaly.py 209; test_c_ispolnenie.py 465 (макс. функция 19). «ИТОГ: все файлы ≤ 500 строк, все функции ≤ 60», код 0. Четвёртый файл (`c_ispolnenie_yadro.py`) не понадобился.

## G2 — свои тесты проходят
CHECK: python3 -m pytest tests/diap/test_c_variant.py tests/diap/test_c_signaly.py tests/diap/test_c_ispolnenie.py -q
EXPECT: 0 failed
EVIDENCE: 100 passed in 1.06s (58 + 15 + 27), код 0

## G3 — каждая мутация «М:» контракта (Т2.1–Т2.4, Т2.6–Т2.9, Т2.12) проверена в копии: тест падает
CHECK: python3 scratchpad/mutacii_c2a.py (копия трёх модулей в временном каталоге, подложенная ошибка, pytest своего файла тестов; три «контроля» без мутации обязаны пройти)
EXPECT: во всех строках «упал: да», три контроля — «прошёл»
EVIDENCE: 32 мутации, 32 «да»; контроли c_variant / c_signaly / c_ispolnenie — «прошёл»; «ИТОГ: все мутации пойманы». Таблица — в `C2a_OTCHET.md`. Точечно: Т2.2 ловит `test_t22_…`, protiv по сырому событию — `test_t27_protiv_…`, обе комиссии — `test_t23_…`.

## G4 — прогон на настоящих данных разработки
CHECK: не требуется (лист Ц2а — синтетика; настоящие данные не читаются вовсе)
EXPECT: —
EVIDENCE: не требуется; настоящие данные не открывались

## G5 — скорость ядра (раздел 6 контракта): синтетика размера H1 (17 бумаг × 17 163 бара = 291 771) и M10 (17 × 102 978 = 1 750 626), после прогрева
CHECK: python3 scratchpad/skorost_c2a.py H1; python3 scratchpad/skorost_c2a.py M10 (события + `pozicii` + `v_dni`, `top_n` 5, стоп, цель, maks_barov)
EXPECT: H1 ≤ 1 с, M10 ≤ 5 с на вариант (без прогрева/без загрузки данных, которые у Ц1)
EVIDENCE: H1: события 0,01 с, ядро 0,03 с, дни 0,01 с (прогон 0 с загрузкой кэша numba — 0,24 с); 24 438 сделок. M10: события 0,06 с, ядро 0,11 с, дни 0,02 с (прогон 0 — 0,32 с); 76 257 сделок. Цель выполнена с запасом ≥ 10×; `vybor` (× кандидатов) и `dopusk_bumagi` (× 2) считает Ц2б.

## G6 — git status показывает только файлы владения листа
CHECK: git status --short | grep -E "c_variant|c_signaly|c_ispolnenie|GATES_C2a|C2a_OTCHET"
EXPECT: только файлы Ц2а
EVIDENCE: ?? GATES_C2a.md, c_ispolnenie.py, c_signaly.py, c_variant.py, test_c_ispolnenie.py, test_c_signaly.py, test_c_variant.py (+ C2a_OTCHET.md). Чужие неотслеживаемые файлы (Ц1, Ц2б, Ц3, `C_KONTRAKT.md`, задания) — не мои; изменён только `ZHURNAL.md` (M) — не мой (дирижёра).

## G7 — стык Ц2а ↔ Ц2б: имена и сигнатуры из задания
CHECK: python3 -c "inspect.signature для normalizovat, hash_opisaniya, OtkazVarianta, sobytiya, pozicii, v_dni" + `test_stik_c2b_signatury`
EXPECT: pozicii(rynok, op, sobytiya_po_bumagam, zapret=None, granicy=None); v_dni(bary, poz, komissiya=0.0005); sobytiya(bary, op)
EVIDENCE: normalizovat(opisanie); hash_opisaniya(opisanie); OtkazVarianta(ValueError); sobytiya(bary, op); pozicii(rynok, op, sobytiya_po_bumagam, zapret=None, granicy=None); v_dni(bary, poz, komissiya=0.0005). Тесты соседа `tests/diap/test_c_dvizhok.py` + `test_c_otbor.py` на моих настоящих модулях: 138 passed.

## G8 — свои тесты не краснеют в общем прогоне с чужими
CHECK: python3 -m pytest tests/diap -q -k "test_c_"
EXPECT: 0 failed среди файлов Ц2а
EVIDENCE: 375 passed, 3 errors — все три в `test_c_integr.py` (Ц3, не мой лист; ожидаемо до готовности соседей). Первый общий прогон дал 26 failed в `test_c_ispolnenie.py` из-за утечки подмены `sys.modules` из `test_c_dvizhok.py:332` (см. отчёт); исправлено автоиспользуемой фикстурой в моём файле тестов.

## ABANDON (только с причиной; гейт не удалять и не переписывать)
—

## Реестр
закрыто 8 из 8; ABANDON: 0; pending: 0 (G4 — «не требуется» по заданию)

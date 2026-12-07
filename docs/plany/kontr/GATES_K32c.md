# GATES_K32c — свод после открытий № 45–48 на основном ряде ставки (07.12.2026)

Сценарий ворот не запускался, `out/pravila/vorota/` не читался.

## Причина (воспроизведена: `pytest tests/test_kontr_pr_k32b_stavka.py::test_svod_19_i_22` до правки — ValueError X11)
X11 нет в `VOROTA_STAVKA.csv` (там 44 первых открытия). Числа X11 — в `VOROTA_X11.csv`: основные столбцы (-0.10155, 0.02916) и `…_prezhnyaya_stavka` (-0.10199, 0.02698).
`otchet.py` (перезапуск круга 23) кладёт в `SVOD_OTKRYTIJ.csv` основные столбцы `VOROTA_<id>.csv`. У 44 открытых до смены ряда это прежний ряд, у № 45+ — уже основной.
`svod_semejstv._na_osnovnom_ryade` считал, что в `SVOD_OTKRYTIJ.csv` у всех прежний ряд, и сверял с прежним рядом (-0.10199, 0.02698). В тексте ошибки «VOROTA_STAVKA» — название источника, X11 там нет. Так же была неверна и сверка знака.

## G1 причина названа и воспроизведена
EVIDENCE: см. выше; 5 красных тестов воспроизведены до правки.

## G2 пять тестов зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k32b_stavka.py tests/test_kontr_pr_k31_svod.py tests/test_kontr_pr_k32c_posle_smeny.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: `43 passed`. Правка: `paket_stavka.posle_smeny` (признак по содержимому: варианта нет в VOROTA_STAVKA.csv) и `svod_semejstv._na_osnovnom_ryade`: числа и знак `SVOD_OTKRYTIJ.csv` сверяются с основным рядом у открытых после смены, с прежним — у прочих.

## G3 мутант падает; новый тест «открыт после смены ряда» зелёный
CHECK: `python3 -m pytest tests/test_kontr_pr_k32c_posle_smeny.py -q -p no:cacheprovider`
EXPECT: passed
EVIDENCE: passed (в составе G2). Синтетика c1: основной 0.45/0.5, прежний −0.1/0.5, знак 1 → 0. Мутант `posle_smeny = False` → ValueError; ещё два обратных (прежние числа в своде; знак не по основному ряду) → ValueError. Мутант K32b «45–47 теряются» перестроен: `_novye_otkrytiya` больше не единственный источник (SVOD_OTKRYTIJ их уже содержит), теперь мутант — «только 44 из VOROTA_STAVKA».

## G4 свод за 19 кругов побайтно прежний
CHECK: `git diff --stat -- docs/plany/kontr/pravila/SVOD_SEMEJSTV.md docs/plany/kontr/pravila/SVOD_SEMEJSTV.csv`
EXPECT: пусто
EVIDENCE: пусто (`SVOD_SEMEJSTV_22.*` тоже без изменений)

## G5 своды за 22 и 23 круга
CHECK: `python3 -m moex_volatility.kontr.pravila.svod_semejstv --do-kruga 22` / `23`; ширина строк в блоках кода
EXPECT: 800 / 47 и 824 / 48; ширина ≤ 60
EVIDENCE: 19: 364 / 728 / 44, знак 9 / 9; 22: 400 / 800 / 47, 9 / 9; 23: 412 / 824 / 48, 9 / 9; `razryv_otkr` 50 / 100 / 4 (лучший X11), `ibs` и `shirota` по 4 варианта / 8 попыток, открытий 0; максимум ширины 59. Новые файлы: `SVOD_SEMEJSTV_23.md/.csv`, `SEMEJSTVA_VSEH_23.csv`.

## G6 весь набор kontr_pr
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider`
EVIDENCE: `2718 passed, 17 failed`. 16 — `test_kontr_pr_k36_mutanty.py` (движок K37, чужие). 1 — `test_kontr_pr_k31_paket.py::test_schetchiki_728_44`, строка 279 ждёт 47 строк `VOROTA_REESTR.csv`, после AA01 их 48 (файл вне владения K32c; правка `== 47` → `== 48`).

## G7 только владение; пакет I06
CHECK: `git status --short`; `test_shirina_i_povtor_pobajtno`
EVIDENCE: мои: `svod_semejstv.py`, `paket_stavka.py`, `tests/test_kontr_pr_k32b_stavka.py`, новый `tests/test_kontr_pr_k32c_posle_smeny.py`, выходы `*_23`, этот файл; остальные изменённые — K37. Пакет в другой каталог = файлы каталога побайтно (passed) — числа I06 не менялись, пересборка не нужна.

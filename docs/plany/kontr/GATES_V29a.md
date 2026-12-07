# GATES V29a — переподпись VERIFY_X11, VERIFY_Y07, VERIFY_Y10 (07.12.2026 16:50 по `date`)

## G1 таблицы кругов 20, 21 на текущем коде побайтно прежние
CHECK: `python3 -m moex_volatility.kontr.pravila.krug --karta N --out <врем.>` (N = 20, 21), затем `cmp` каждого из 10 файлов с `docs/plany/kontr/pravila/KRUG_N*.csv`
EXPECT: `cmp` молчит, 10 из 10 по каждому кругу
EVIDENCE: 20 из 20 файлов «same» (cmp без различий)

## G2 свои числа трёх кандидатов = автор (допуск 1e-6)
CHECK: `sverka26.py X11`, `sverka28.py Y07,Y10`, `v29a_bl.py` (scratchpad; мой движок moy26)
EXPECT: макс расхождение < 1e-6
EVIDENCE: показатели ≤ 4,99e-8; годы ≤ 4,8e-10; половины ≤ 4,9e-7 (дней не равны 0); бумаги ≤ 5e-9; моменты ≤ 4,1e-7. S1 следующий бар: X11 Шарп 0,755005, без 3 дней 0,621401, сделок 95; Y07 0,724236 / 0,628202 / 53; Y10 0,758159 / 0,559220 / 95; расхождение с KRUG ≤ 2,5e-10

## G3 ставка на разработке равна прежней и факту
CHECK: `stavka_razrabotka.stavka(daty, "osnovnoj")` против `"prezhnij"` и против `klyuchevaya_stavka.csv` (свой разбор CSV, значение с data_vstupleniya), даты 2015-03-27…2021-12-30 (рабочие 1765, календарные 2471)
EXPECT: расхождение 0
EVIDENCE: osn==prezh по kr_ann и rf_cd (расхождение 0); osn и prezh против факта: max 0; NaN 0

## G4 три файла переподписаны
CHECK: `python3 .../scratchpad/sverka_heshej.py X11 Y07 Y10` (PYTHONPATH = корень копии)
EXPECT: `VSE_OK`
EVIDENCE: `VSE_OK`; sha_koda 72421b02…2ac9 -> 6bc8f1cc6532b3f7a39afa166b8ae8682b6ed9b60ff014420f75e0f7c7dd4a12; sha_dannyh и sha_varianta_json не менялись

## G5 правлены только три файла VERIFY и гейты
CHECK: `git status --short`
EXPECT: M только VERIFY_X11/Y07/Y10.md, новый GATES_V29a.md; код не тронут
EVIDENCE: изменены три VERIFY (M); GATES_V29a.md; `moex_volatility/kontr/out/` — ранее существовавший неотслеживаемый каталог (в начале задания уже был в статусе)

Закрыто 5 из 5.

# GATES K29 — ключ `sborka` (S1 и S2 как сумма стратегий других вариантов), варианты W01–W04, 07.12.2026

Контракт: `pravila/KARTOCHKA_19.md`, «Определение нового блока». Копия `PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`, без коммита. Все CHECK — из корня копии.
T = `python3 -m pytest -q -p no:cacheprovider`.

## G1 — сборка из одного члена с весом 1 = сам вариант (все числа таблицы круга побайтно, кроме id и хэша)
CHECK: T tests/test_kontr_pr_k29_summa.py -k odin_chlen; T tests/test_kontr_pr_k29_razrabotka.py
EXPECT: passed, 0 failed
EVIDENCE: summa -k odin_chlen: 8 passed (d1, d2, w1, r1 × два определения; KRUG/gody/tikery побайтно, моменты, ряды, сделки); razrabotka: 3 passed (одна сборка E02 на данных разработки = вариант: показатели, портфель, моменты, половины)

## G2 — сборка из двух и более членов = сумма отдельных прогонов (net, комиссия, доход, |позиция|, сделки); мутанты «среднее вместо суммы», «взаимозачёт комиссии», «вес не применяется к комиссии», «дни без общего дня теряются» ловятся
CHECK: T tests/test_kontr_pr_k29_summa.py tests/test_kontr_pr_k29_razrabotka.py
EXPECT: passed, 0 failed
EVIDENCE: 24 passed (4 состава на синтетике × 2 исполнения; пробная сборка ZZ29 на разработке × 2 определения; 7 мутантов сложения пойманы, верный код проходит)

## G3 — члены с разными ТФ (1d, 1w, 10m), den, блоками; оба определения и оба исполнения; мутанты «другое исполнение», «другое определение»; честность
CHECK: T tests/test_kontr_pr_k29_chleny.py
EXPECT: passed, 0 failed
EVIDENCE: 7 passed (четыре члена d1/d2/w1/r1 × два определения; json члена не влияет; два мутанта; порча будущего после пятницы 05.07.2019 не меняет прошлых рядов, после — меняет)

## G4 — `KRUG_N_sborka.csv`: наибольшая и средняя суммарная позиция, Шарпы членов, корреляции — известный ответ; у круга без сборок файла нет
CHECK: T tests/test_kontr_pr_k29_tablica.py
EXPECT: passed, 0 failed
EVIDENCE: 6 passed (независимый pandas-расчёт; веса > 1 дают позицию > 1; файл только у кругов со сборкой, детерминирован; круг без ключа opredelenie)

## G5 — хэш и замок: правка JSON члена меняет хэш сборки; ворота на синтетике открывают сборку, повтор запрещён; `VOROTA_<id>_sborka.csv`
CHECK: T tests/test_kontr_pr_k29_vorota.py
EXPECT: passed, 0 failed
EVIDENCE: 5 passed (одна строка реестра, повтор → «уже есть в реестре», Otkaz при правке члена после проверки, хэш зависит от весов/состава/стратегий)

## G6 — ошибки загрузки по списку контракта
CHECK: T tests/test_kontr_pr_k29_oshibki.py
EXPECT: passed, 0 failed
EVIDENCE: 22 passed (7 видов контракта + лишние ключи, нет S1/S2, член сам по себе)

## G7 — отчёт (`otchet.py`) строится для круга со сборками и для открытой сборки
CHECK: T tests/test_kontr_pr_k29_otchet.py
EXPECT: passed, 0 failed
EVIDENCE: 2 passed (круг со сборкой; открытая сборка; без строки в SEMEJSTVA_OTCHETA.csv — прежняя понятная ошибка K26)

## G8 — регресс: `krug --karta 1…18` во временные каталоги, `cmp` всех `KRUG_<N>*.csv` с `docs/plany/kontr/pravila/` (в т.ч. столбец hesh_varianta)
CHECK: цикл `python3 -m moex_volatility.kontr.pravila.krug --karta N --out <tmp>` (3 процесса) + `cmp` каждого файла
EXPECT: 0 расхождений
EVIDENCE: сравнено 126 файлов, расхождений 0 (все 18 кругов rc=0, 3–13 с каждый); KRUG_4/5/6_poloviny.csv командой krug не создаются — вне регресса

## G9 — W01–W04 и `KARTOCHKA_19.json` = карточка (состав, стратегии, веса; W02 — 43 члена, суммы весов семейств = 1); мутанты; толкования
CHECK: T tests/test_kontr_pr_krug19_karta.py; ls docs/plany/kontr/pravila/KRUG_19_opredeleniya.md
EXPECT: passed; файл есть
EVIDENCE: 46 passed (ожидание из текста карточки; 36 мутантов пойманы); KRUG_19_opredeleniya.md записан (Р218–Р228)

## G10 — все тесты `test_kontr_pr_*` зелёные; `DVIZHOK.md` — «Дополнение K29»
CHECK: T tests/test_kontr_pr_*.py; grep -c "Дополнение K29" docs/plany/kontr/pravila/DVIZHOK.md
EXPECT: passed (было 2061), 0 failed; grep ≥ 1
EVIDENCE: 2155 passed, 18 failed (КРАСНОЕ). Все 18 — старые тесты `test_kontr_pr_krug10…18_karta.py`: они читают ВСЕ `varianty/*.json`, кроме своих, через `variant.zagruzit` и падают на `W*.json` («неизвестные ключи ['sborka']»); без W*.json те же файлы — 332 passed. Чинится добавлением "W" в исключения (строки в отчёте); сам не правил. Новых тестов K29 — 112, все зелёные. DVIZHOK: grep = 1 раздел «Дополнение K29»

## G11 — `git status --short`: только файлы владения; счёт круга 19 и ворота на настоящих данных не запускались; оценка времени W02
CHECK: git status --short
EXPECT: только файлы владения
EVIDENCE: изменены krug.py, pokazateli.py, pokazateli_schet.py, vorota.py, DVIZHOK.md; новые sborka_zagruzka/schet/tablica.py, tests/*k29*, test_kontr_pr_krug19_karta.py, W01–W04.json, KARTOCHKA_19.json, KRUG_19_opredeleniya.md, GATES_K29.md; `moex_volatility/kontr/out/` — untracked уже до начала работы. Круг 19 и ворота на настоящих данных не запускались; пробная сборка ZZ29 (5 членов, вне W) — только в scratchpad; оценка W02 ≈ 15–20 с (в DVIZHOK)

## ABANDON
ABANDON: G10(часть) 18 старых тестов krug10–18_karta красные из-за самого наличия W*.json; правка чужих тестов запрещена заданием — нужна правка дирижёром

## Реестр
закрыто 10 из 11; ABANDON: 1 (G10, часть); pending: 0

# GATES — M6a: замечания кода круга 2, проверка цепочки, круг 3 (карточка K3), kodir, 05.12.2026 (04:58 → 06:47 по `date`)
Все команды — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap`.

## G1 — сверка E1; прежние строки реестра и таблиц вариантов побайтно прежние (кроме заполненного пустого ключа входов и новых столбцов справа)
CHECK: python3 scripts/diap/m_krug.py --sverka-e1; python3 scripts/diap/m_proverka.py --shagi "E1,реестр: только,таблицы кругов"
EXPECT: «E1: 12 показателей совпали, макс. разность 0.00e+00 ≤ 1e-9»; шаги «сверка E1», «реестр: только дополнение», «таблицы кругов: прежние байты» — OK
EVIDENCE: E1: 12 показателей совпали, макс. разность 0.00e+00 ≤ 1e-9; OK: реестр: только дополнение (строк 115 (в HEAD 92), хэши уникальны, прежние столбцы побайтно те же); OK: таблицы кругов: прежние байты (2 таблицы: прежние байты строк на месте). `git diff --stat` реестра до K3: 55 строк изменены (ключ), строки не удалялись.

## G2 — раздел А: 7 замечаний → тесты → мутации ловятся
CHECK: python3 -m pytest tests/diap/test_m_krug3_zamechaniya.py tests/diap/test_m_krug3_pereschet.py tests/diap/test_m_krug3_dvizhok.py tests/diap/test_m_mutacii_integr.py -q -p no:cacheprovider
EXPECT: passed, 0 failed (25 мутаций в копии кода: без ошибки тесты проходят, с ошибкой падают)
EVIDENCE: тесты замечаний 21, пересчёт 7, движок 26 — passed; мутации: «25 passed in 113.03s» (перечень «замечание → тест → мутация» — M6a_OTCHET.md). Мутация «рабочий пула не обрезает кэш» первым прогоном НЕ ловилась (эталон считался той же мутируемой функцией); эталон переписан на `R.kesh_validacii`, после чего 25 из 25.

## G3 — сверка валидации 311–321 с карточкой K3 (Шарп ±0,005, экспозиция ±0,01 п. п., входы точно)
CHECK: python3 scripts/diap/m_krug.py --kartochka K3 --krug 3 --period validaciya --pereschitat --processy 4; python3 scripts/diap/m_sverka_k3.py
EXPECT: расхождения названы с причиной или нет
EVIDENCE: «готово за 291 с, строк добавлено 23»; «K3: вариантов с образцом 11, расходятся 0» (код 0); наибольшая разность Шарпа 0,0005, экспозиции 0,0039 п. п., входы совпали 11 из 11. Таблица «карточка → получено» — M6a_OTCHET.md.

## G4 — круг 3: 23 попытки (S5 13, S6 10); повтор ничего не добавляет
CHECK: python3 scripts/diap/m_krug.py --kartochka K3 --krug 3 --processy 4 (дважды); число строк круга 3 в reestr_popytok.csv
EXPECT: код 0; 23 строки круга 3; второй запуск — «к счёту 0», число строк то же
EVIDENCE: первый: «вариантов 23, к счёту 23 … готово за 615 с»; строк реестра 115 (круг 3: S5 13, S6 10); второй: «вариантов 23, к счёту 0 … готово за 2 с», строк 115.

## G5a — одна команда проверки: шаги OK, подмена ячейки на копии → НЕ OK, код 1
CHECK: python3 scripts/diap/m_proverka.py; python3 -m pytest tests/diap/test_m_proverka.py -q -p no:cacheprovider
EXPECT: все шаги кроме «отчёт --check» — OK; тест подмены ячейки (копия таблиц, `--tabl`) — passed
EVIDENCE: 9 шагов из 10 OK (сверка E1; реестр; таблицы кругов; реестр из частей: 110 строк, разность 0; таблицы пересобираются побайтно: 8; мера и планка: 220 строк; ключи входов; даты; pytest -k test_m_: 379 passed); `test_m_proverka.py`: 14 passed, в их числе `…podmena_yachejki_tablicy_kruga_na_kopii_krasnaya_kod_1` (оригинал → код 0, копия с подменённой `mera_strategii` → «НЕ OK: мера и планка», код 1) и `…prezhnie_tablicy_izmenena_prezhnyaya_yachejka_krasnyj`.

## G5b — шаг «отчёт --check» (`m_otchet.py --check`) OK
ABANDON: G5b файл `OTCHET_CHESTNYJ.md` принадлежит другому листу и мне запрещён: он собран по двум кругам («планка П0 не взята»), по трём кругам пересборка говорит «планка П0 взята». Нужно пересобрать `python3 scripts/diap/m_otchet.py` его владельцу; после этого шаг станет OK без правок моего кода.
CHECK: python3 scripts/diap/m_proverka.py --shagi "отчёт"
EXPECT: OK
EVIDENCE: НЕ OK: отчёт --check (код 1: «… за 2 круга: планка 0 не взята» ≠ пересборка «… за 3 круга: планка П0 — Шарп обеих стратегий выше нуля»); код возврата m_proverka.py — 1 только из-за этого шага.

## G6 — тесты test_m_
CHECK: python3 -m pytest tests/diap -q -k test_m_ -p no:cacheprovider
EXPECT: passed, 0 failed
EVIDENCE: 379 passed, 330 deselected in 136.76s (код 0).

## G7 — a_proverka.py с новым шагом
CHECK: python3 scripts/diap/a_proverka.py
EXPECT: все шаги OK, итог «OK», код 0
EVIDENCE: 8 шагов OK (в том числе «m_proverka --bez-pytest» 18 с, pytest not integr 82 с), итог «OK», код 0; тесты `test_a_proverka.py` — было 7 шагов → стало 8 (21 passed).

## G8 — git status: из моих только файлы владения
CHECK: git status --short -uall
EXPECT: только файлы владения M6a; прочее — чужие листы (m_otchet*, m_ustojch*, OTCHET_CHESTNYJ.md, K3.md, ZHURNAL.md, cikly.md и их отчёты) 
EVIDENCE: мои: scripts/diap/{a_proverka,m_krug,m_krug_tablicy,m_otbor,m_tablicy2,m_validaciya,m_vhody,m_vybor}.py (M), {m_reestr,m_obshchij,m_klyuchi,m_pereschet,m_perestroit,m_proverka,m_sverka_k3}.py (??); tests/diap/test_a_proverka.py (M), test_m_{krug3_dvizhok,krug3_zamechaniya,krug3_pereschet,proverka,mutacii_integr}.py (??); docs/plany/diap/{reestr_popytok.csv (M), kartochki/K3_varianty.json, GATES_M6a.md, M6a_OTCHET.md, tables/m_krug1/2_varianty, m_pary, m_luchshij_*, m_validaciya, m_vybor_po_validacii (M), m_krug3_varianty (??), vyhod/m/krug3, vyhod/m/validaciya/krug3, vyhod/m/pereschet_klyuchej.csv (??)}. Не мои — перечень в M6a_OTCHET.md.

## G9 — столбец poziciya_na_poslednem_bare справа во всех таблицах вариантов; прежние значения побайтно те же; 7 вариантов найдены
CHECK: python3 scripts/diap/m_proverka.py --shagi "таблицы"
EXPECT: прежние байты строк на месте; ненулевое значение у S6 № 03, 13, 22, 23, 24 и S5 № 22, 23 круга 1
EVIDENCE: «таблицы кругов: прежние байты — OK (2 таблицы)»; `m_krug1_varianty.csv`: ненулевые S6 03 (1), 13 (1), 22 (2), 23 (2), 24 (1) и S5 22 (1), 23 (1) — 7 из 7; `m_krug2_varianty.csv` и `m_krug3_varianty.csv` — нулей, столбец последний.

## G10 — старые строки реестра: пересчёт во временный каталог, сверка 1e-6, ключ только при совпадении
CHECK: python3 scripts/diap/m_pereschet.py --krugi 0,1,2 --processy 3 --zapisat; python3 scripts/diap/m_proverka.py --shagi "ключи"
EXPECT: «совпало N / не совпало M»; ключ заполнен только у совпавших
EVIDENCE: «подтверждений 174, круг 0: 5; НЕ СОВПАЛО: 0»; «ключ заполнен в строках реестра: 55» (круг 0 — 5, круг 1 — 50); подтверждено пересчётом 87 строк test и 87 строк validaciya (позиции частей побайтно 174 из 174, наибольшая разность показателей 4,99e-07); шаг «ключи входов» OK (test 530321bd569e5131, validaciya fa13f7a040e1bf5b).

## Реестр
закрыто 11 из 12; ABANDON: 1 (G5b); pending: 0

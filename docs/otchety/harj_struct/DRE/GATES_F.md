# GATES — Раздел F пакета Ж-301: карта выпуска W15-DRe вперёд, arhitektor, 20.11.2026

Записано до работы: 20.11.2026 17:0x MSK по `date`. Только чтение кода и данных (метаданные, даты, sha); расчётов прогнозов на новых датах, загрузки данных, переобучения нет. Скрипты проверки — в scratchpad `…/scratchpad/dref/` (далее `$S`), запускаются `python3 -I $S/<скрипт>.py`.
`$S` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/dref`.

Снимок до работы: HEAD `cc5f7301`, ветка `gl3-r6-h5-dev`, `git status --short` — 4170 строк, sha256 вывода `20c1c326…2953` (дерево общее с агентами H/HT, поэтому изоляция проверяется по входам, а не по всему дереву).

## G1 — документ карты существует и содержит разделы 1–4 пакета (цепочка, данные, ответ, заморозка)
CHECK: grep -c -E '^## (1|2|3|4)\. ' docs/otchety/harj_struct/DRE/VYPUSK_KARTA.md
EXPECT: 4
EVIDENCE: 4 (rc 0; 20.11 17:24)

## G2 — у каждого звена цепочки (от склада wdr-1 и W9-U1n до K1/K2/K3, cfg8, X1, W5, S-RCK, W1-A, W8 и далее до сырых баров) указаны файл кода, штатный выпуск вперёд (да/нет/частично), замороженный артефакт и время доступности; звенья найдены по коду, а не по памяти
CHECK: python3 -I $S/chain.py   (печатает граф зависимостей рядов по коду и путям чтения; затем сверка: каждое имя звена из вывода встречается в таблице раздела 1 документа — `python3 -I $S/doc_chk.py chain`)
EXPECT: chain.py rc 0; doc_chk chain: «missing: 0»
EVIDENCE: отступление в команде (см. внизу): граф путей по коду — `python3 $S/closure.py --paths` rc 0, 44 строки «модуль -> пути»; `python3 $S/doc_chk.py chain` rc 0: «узлов 21, нет в разд. 1: []», «путей боевого пути из кода 30, вне документа: []», «missing: 0». Мутант (W5-G убран из таблицы) пойман: «missing: 1» (`mut.py`).

## G3 — последние даты данных измерены по файлам (бары SBER M10 архив и fwd, рынок/IMOEX, RV/rck, ряды W9-U1n, W15-DR*, K1/K2/K3, cfg8, X1, W5, S-RCK, склады data/fwd/*)
CHECK: python3 -I $S/last_dates.py   (читает только столбцы дат parquet/csv; печатает путь, sha256, первую и последнюю дату, число строк)
EXPECT: rc 0; для каждого склада строка с датами; числа раздела 2 документа совпадают с выводом (`python3 -I $S/doc_chk.py dates` → «mismatch: 0»)
EVIDENCE: `python3 $S/last_dates.py` rc 0, 35 parquet + 4 npz, все строки с датами (последняя сессия — 2026-11-10 во всех складах; на диске склад V7 и z — 2026-02-27); `python3 $S/doc_chk.py dates` rc 0: «строк разд. 2 сверено 24 из 24; расхождения: []», «mismatch: 0». Мутант (d … 2026-11-08 у DRe) пойман: «mismatch: 1».

## G4 — способ пополнения данных установлен по существующему коду и документам (штатный загрузчик, бесплатный источник), без запуска загрузки
CHECK: python3 -I $S/doc_chk.py loaders   (для каждого загрузчика, названного в разделе 2, файл существует в репозитории)
EXPECT: «missing: 0»
EVIDENCE: `python3 $S/doc_chk.py loaders` rc 0: ['scripts/dannye/fwd_mkt_m10.py', 'scripts/dannye/fwd_sber_m10.py'], «missing: 0». Загрузка не запускалась; время — из MANIFEST.json раунда 11.11.

## G5 — список заморозки = замыкание импортов боевого пути выпуска (wdr_walk, wdr_data и модули, через которые выпускается W9-U1n и его входы), sha256 — текущие
CHECK: python3 -I $S/closure.py   (AST-замыкание импортов внутри репозитория + shasum каждого файла); затем `python3 -I $S/doc_chk.py closure` (каждый файл замыкания и его sha есть в разделе 4)
EXPECT: closure.py rc 0; doc_chk closure: «missing: 0, sha_mismatch: 0»
EVIDENCE: `python3 $S/closure.py` rc 0, «files: 296»; `python3 $S/doc_chk.py closure` rc 0: «замыкание 296 файлов, артефактов 48, строк sha в разд. 4: 344», «missing: 0, sha_mismatch: 0 []». `frz_cmp.py`: с W15/DR/FREEZE.json общих 57, sha ≠ 0; с FREEZE_v2.json общих 134, sha ≠ 0; вне обеих 124. Мутант (sha wdr_walk изменён) пойман: «missing: 1».

## G6 — главный ответ (а)–(г): первая честная дата цели t⁺ с обоснованием, недостающие входы с датами, ретроспективные даты, звенья с расчётом «вперёд» и наличие штатного выпуска
CHECK: grep -c -E '^### 3\.(а|б|в|г) ' docs/otchety/harj_struct/DRE/VYPUSK_KARTA.md
EXPECT: 4
EVIDENCE: 4 (rc 0)

## G7 — первая честная дата согласована с календарём: она — торговый день MOEX после сегодняшнего `date` и после оценки инженерной работы; все даты после 2026-11-10 до неё помечены ретроспективными (проверка по календарю торгов из существующих данных и правилу выходных; праздники ноября–декабря — по существующему календарю проекта, если он есть)
CHECK: python3 -I $S/doc_chk.py dates_logic
EXPECT: «ok»
EVIDENCE: `python3 $S/doc_chk.py dates_logic` rc 0: «первая честная 2026-11-30 (день недели 0), сегодня 2026-11-20; ретро по правилу 13: 2026-11-11…2026-11-27; в документе 13», «ok». Праздники — по `docs/otchety/harj_x1/W5_CALENDAR_PIT.csv` (weekday_closed; строк после 2026-11-08 нет — ❓ 3 документа); `data/calendar/torgovye_dni_moex.csv` кончается 2024-12-30. Мутанты (дата 2026-11-28 — суббота; выброшена 2026-11-27 из ретро) пойманы: «FAIL», «FAIL».

## G8 — входы не изменены моей работой (только чтение): sha256 баров SBER архив/fwd, IMOEX, rck, W9-U1n, W15-DRe, замка Л6 равны снимку CARD.md W15/DR разд. 3 (или снимку в начале работы, если менялись до неё — тогда это отмечено)
CHECK: python3 -I $S/last_dates.py --sha-only; сверка с таблицей CARD.md (doc_chk inputs)
EXPECT: «changed: 0» относительно снимка начала работы
EVIDENCE: `python3 $S/last_dates.py --sha-only` rc 0 (17:24): 6 входов CARD.md W15/DR разд. 3 (бары SBER архив и fwd, IMOEX, замок Л6, rck, W9-U1n) — все «ok», «changed: 0». W15-DRe (в CARD нет sha): dcc859704b29308d в начале (17:1x) и в `artifacts.py` (17:2x) — равны.

## G9 — я писал только в свои файлы
CHECK: git status --short docs/otchety/harj_struct/DRE ; ls $S
EXPECT: в DRE из моих — только VYPUSK_KARTA.md и GATES_F.md (файлы DRE_HIST*/GATES_H*/GATES_HT* — других агентов); прочее — только в $S
EVIDENCE: `git status --short docs/otchety/harj_struct/DRE` → «?? docs/otchety/harj_struct/DRE/» (каталог новый); `ls` каталога: DRE_HIST.md, DRE_HIST_T1–T3.csv, GATES_H.md (агент H, 17:08–17:09) и мои GATES_F.md, VYPUSK_KARTA.md. `ls $S`: artifacts.py, closure.py, doc_chk.py, frz_cmp.py, last_dates.py, mut/, mut.py, schema.py, sessions.py. Общее дерево меняют и другие агенты, поэтому `git status` всего дерева доказательством не служит. Неизменность входов проверяет G8. Коммитов нет.

## ABANDON (только с причиной; гейт не удалять и не переписывать)

## Отступления
- В CHECK записано `python3 -I`. Под `-I` не видны numpy и pyarrow из пользовательского каталога (`ModuleNotFoundError: numpy`). Системный python 3.9.6 не знает `-P`. Все скрипты запущены как `python3 $S/<скрипт>.py`: это мои файлы в scratchpad, чужого кода рядом нет.
- G2: `chain.py` не создавался. Граф путей по коду даёт `closure.py --paths` (тот же AST-обход), сверка — `doc_chk.py chain`.

## Реестр
закрыто 9 из 9; ABANDON: 0; pending: 0

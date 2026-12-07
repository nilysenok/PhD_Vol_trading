# GATES — К9: правка текстов пакета HAR-J по находкам П4 и П5, автор, 07.12.2026

Источники находок: `ITOG2/PROVERKA_BLOK11_P4.md` (Р1–Р3), `OKNO2/PROVERKA_BLOK11_P5.md` (разделы 2, 3, 5). Числа движка, версия, счётчики 4650 / 4527 не меняются; новых прогонов модели нет. Правятся генераторы, файлы пересобираются.

## G1 — правило фильтра описано для базовой (две границы, 1,25·max, F = mean^(1/0,625))
CHECK: grep -c "1/0,625" docs/plany/harj/ITOG2/ITOG.md docs/plany/harj/PRILOZHENIE/P_g_filtr.md
EXPECT: в обоих файлах не меньше 1; п. 5 карточки («F = mu²») помечен как не относящийся к базовой
EVIDENCE: ITOG.md 1, P_g_filtr.md 1; в P_g правило базовой — отдельный абзац, п. 5 помечен «к базовой не относится»

## G2 — разбивка замен по границам: либо таблица из готовых рядов, либо запись «нет»
CHECK: ls data/regen/gl3v/HARJ/ITOG2 ; grep -n "ŷ до фильтра не сохранён" docs/plany/harj/ITOG2/ITOG.md
EXPECT: ряда ŷ до фильтра в пакете нет -> таблица не добавляется, в отчёте — «нужен новый прогон»
EVIDENCE: ряда ŷ до фильтра в data/regen/gl3v/HARJ/ITOG2 нет; ITOG.md п. 7 «ряд ŷ до фильтра не сохранён» -> таблица не добавлена; нужен новый прогон (не запускался)

## G3 — ссылка на столбец R14 («Лучшая версия»)
CHECK: grep -c "столбец «точная версия»" docs/plany/harj/ITOG2/ITOG.md
EXPECT: 0
EVIDENCE: 0

## G4 — «Таблица 3.1» в ITOG.md и P_b не означает таблицу по 17 бумагам
CHECK: grep -c "[Тт]аблиц[аеы] 3\.1" docs/plany/harj/ITOG2/ITOG.md docs/plany/harj/PRILOZHENIE/P_b_bumagi.md
EXPECT: 0 / 0
EVIDENCE: 0 / 0

## G5 — P_z_irao: наименьшее изменение названо по данным (h22 full)
CHECK: grep -n "от +2,5" docs/plany/harj/PRILOZHENIE/P_z_irao.md
EXPECT: фраза называет h22 full (наименьшее +2,49 %), выбор по неокруглённым значениям
EVIDENCE: «от +2,5 % (h22 full) до +17,0 % (h1 т2019)»; выбор по неокруглённым значениям (`pr_z.py`)

## G6 — pr_spravka.check() ничего не пишет
CHECK: shasum -a 256 data/regen/gl3v/HARJ/PRIL/*.parquet до и после `harj_pril --check`, `--spravka --check`, pytest
EXPECT: суммы равны; в check() нет записи на диск
EVIDENCE: суммы равны во всех трёх случаях; mtime шести файлов 12:41:47 не менялся; compute() ничего не пишет, запись — только в write() (команда `--spravka`)

## G7 — вывод OKNO2 и P_a: расширяющееся окно точнее базовой, значимость, версия не менялась
CHECK: grep -n "асширяющееся окно точнее" docs/plany/harj/OKNO2/OKNO2.md docs/plany/harj/PRILOZHENIE/P_a_okna.md
EXPECT: по одному совпадению в каждом файле; числа из OKNO2_M17.csv и OKNO2_DM.csv (функция `ras_phrase`)
EVIDENCE: оба файла; «на 5,2–8,6 % (h1 / h5 / h22: 8,6 / 5,2 / 7,2 %)», по Холму значимо только в варианте «карточка» на h1 и h5, «проект» — нигде; версия по таблице не менялась

## G8 — «один день LKOH»: в моих файлах фразы нет (она в OTCHET_BLOK11.md, вне владения)
CHECK: grep -rn "LKOH, 09.01.2026\|одного дня" docs/plany/harj/OKNO2/OKNO2.md docs/plany/harj/PRILOZHENIE docs/plany/harj/ITOG2/ITOG.md
EXPECT: пусто -> правка вне владения, в отчёте; 24,1 и 17,4 % не вписываются (потерь без строки LKOH в рядах пакета нет)
EVIDENCE: пусто (0 совпадений); фраза только в `ITOG2/OTCHET_BLOK11.md`, строка 69 — не правлена

## G9 — зазор 1 секунда назван по данным (круги 14, 15, 16)
CHECK: grep -n "наименьший зазор" docs/plany/harj/PRILOZHENIE/P_zh_otbor.md
EXPECT: «круги 14, 15, 16»
EVIDENCE: «1 с (круги 14, 15, 16)»; круги берутся по минимуму зазора из данных (`pr_zh.py`)

## G10 — --check пакетов
CHECK: i2_komanda --check; g3_komanda --check; то же с --versiya K11.Jl15 и K15.L6250.J1-5-6-8-10-12.W62.U125; harj_okno2 --check; harj_pril --check (+ --forma, --chisla, --ohrana, --spravka --check)
EXPECT: все ок, код 0
EVIDENCE: все rc=0: i2 и g3 (базовая, K11.Jl15, вторая клетка) «check: ок»; okno2 --check ок; pril --check «9 файлов, пересборка совпала побайтно»; --forma, --chisla, --ohrana, --spravka --check ок

## G11 — числа и ряды прежние
CHECK: шесть чисел в ITOG.md; shasum -a 256 ITOG2/ryady/* ITOG2/ryady_2026/* против снимка до правок; ряды OKNO2 и PRIL против снимков; CENTR/SCHET.json
EXPECT: равны; 4650 / 4527
EVIDENCE: 62 файла ryady и ryady_2026 равны снимку; 84 файла рядов OKNO2 и 6 рядов PRIL равны снимкам; шесть чисел в ITOG.md на месте; SCHET.json 4650 / 4527 (в SCHET_OKNO.json изменилась только строка код_sha256 — код правился)

## G12 — тесты
CHECK: python3 -m pytest -q tests/test_gl3v_harj_pril_*.py tests/test_gl3v_harj_okno2_*.py tests/test_gl3v_harj_itog2_*.py
EXPECT: красные названы с причиной, тесты не правятся
EVIDENCE: 195 passed за 148,9 с; красных 0; тесты не правились

## Реестр
закрыто 12 из 12 (G2 и G8 — закрыты как «данных нет / файл вне владения», см. отчёт); ABANDON: 0; pending: 0

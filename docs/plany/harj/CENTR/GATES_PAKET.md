# GATES — А3 «оговорки пакета», analitik, 06.12.2026

Записано до работы (15:53 по date). Задание:
`docs/zadaniya/2026-12-06_harj_blok8_krug1.md`, раздел А3.
EVIDENCE — вывод команд в 16:04–16:05 (из корня копии).

## G1 — опись требований: строка на каждое требование
CHECK: python3 tmp/harj_paket_a/proverka.py opis
EXPECT: opis ok: 11 strok (bl8 p4a p4b p5a p5b p5c p6 ryadom-g
ryadom-p; bl7 p2 p2-okna p3), u kazhdoj status est|net|chast
EVIDENCE: rc 0; «opis ok: 11 strok iz 11 obyazatelnyh, status
est|net|chast u vseh: True; dop. ['X1', 'P4-2']; net []».
Id в отчёте: 8.4a 8.4b 8.5a 8.5b 8.5c 8.6 8.Rg 8.Rp 7.2 7.2o
7.3; X1 — добавлена (отступление в отчёте); P4-2 — строка
таблицы оговорок со статусом «част.», скрипт счёл её лишней.

## G2 — оговорки разд. 9 ITOG2/ITOG.md перечислены все
CHECK: python3 tmp/harj_paket_a/proverka.py ogovorki
EXPECT: chislo punktov razd. 9 == chislo strok spiska O9-*
EVIDENCE: rc 0; «ogovorki ok: punktov razd. 9 = 7, strok
O9-* = 7».

## G3 — ссылки файл:строка в описи существуют
CHECK: python3 tmp/harj_paket_a/proverka.py ssylki
EXPECT: ssylki ok: vse fajly est, nomera strok <= dlina fajla
EVIDENCE: rc 0; «ssylki ok: proveneno 39, oshibok 0 []».
Короткие ссылки вида `:99-108` (продолжение пути) скрипт не
проверяет.

## G4 — схема файла потерь сверена с чтением рядов чатов
CHECK: python3 tmp/harj_paket_a/proverka.py shema
EXPECT: shema ok: kolonki chteniya chatov (najdeny grep) est
v predlozhennoj sheme
EVIDENCE: rc 0; «shema ok: kolonki chteniya chatov najdeny
{'lgbm': True, 'xgb': True, 'gibrid': True}, vhodyat v shemu
{… True …}; zapretnyh []; prototip full = shema bez rol: True,
T2019 = shema: True». М17 прототипа = контрольным числам:
`python3 -m tmp.harj_paket_a.proto_poteri` → «ITOG ok=True».

## G5 — число таблиц шире 60 знаков в ITOG.md и GLAVA3.md
CHECK: python3 tmp/harj_paket_a/shirina.py
EXPECT: chisla v PAKET_OBZOR.md == vyvod skripta
EVIDENCE: rc 0; «ITOG2/ITOG.md: tablic 19, shire 60: 18,
shirokih strok 224»; «GLAVA3/GLAVA3.md: tablic 11, shire 60:
10, shirokih strok 108»; README рядов 3 / 3 / 18; памятка 0.
Совпадает с таблицей разд. 4 отчёта.

## G6 — таблицы PAKET_OBZOR.md не шире 60 знаков
CHECK: python3 tmp/harj_paket_a/shirina.py --svoj
EXPECT: PAKET_OBZOR.md: 0 shirokih strok tablic
EVIDENCE: rc 0; «PAKET_OBZOR.md: tablic 5, shire 60: 0,
shirokih strok 0».

## G7 — отложенная выборка не читалась моими скриптами
CHECK: grep -lE 'fwd|OTL|test_locked|\.env' tmp/harj_paket_a/*.py
EXPECT: пусто (кроме proverka.py, где это шаблон запрета)
EVIDENCE: «tmp/harj_paket_a/proverka.py» — только шаблон
запрета `BAN`. Прототип отказывает при дате > 2026-02-03
(функция `guard`).

## G8 — вне владения ничего не изменено
CHECK: git status --porcelain -- docs models_v2 tests
EXPECT: только docs/plany/harj/CENTR/PAKET_OBZOR.md,
GATES_PAKET.md (и чужие файлы CENTR других разделов)
EVIDENCE: rc 0. Моё — только `docs/plany/harj/CENTR/`: там
PAKET_OBZOR.md и GATES_PAKET.md; CHUVSTV_OSI.csv,
GATES_OBZOR.md, GATES_DOKAZ.md — разделы А2 и А4. Остальные
неотслеживаемые пути чужие: `CHTENIE/` — А1; `OKNO/*`,
`models_v2/gl3v/harj_okno/` — К1; `docs/otchety/s6_*`,
`docs/tables/*` — не мои, я туда
не писал. Отслеживаемых изменений в
`docs`, `models_v2`, `tests` нет.

## ABANDON

## Реестр
закрыто 8 из 8; ABANDON: 0; pending: 0

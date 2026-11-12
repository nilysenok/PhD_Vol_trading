# GATES — NSR-AUDIT (Ж-262, Ж-263 п. 4–5): аудит новизны трёх направлений, arhitektor, 12.11.2026

Задание: `docs/zadaniya/2026-11-12_nsr_audit_arhitektor.md`; блоки владельца: `docs/zadaniya/2026-11-12_harj_nsr_blok.md`, `docs/zadaniya/2026-11-12_harj_b10_close_blok.md` (п. 4–5, переданы дирижёром 21:36).
Только чтение. Владение — четыре файла: `NSR_AUDIT.md`, `NSR_MECH.csv`, `NSR_DATA.md`, этот файл (все в `docs/otchety/harj_struct/`).
Обозначения: `R=/Users/nilysenok/Desktop/Старое/PhD_Vol_trading`, `H=$R/docs/otchety/harj_struct`, `S=<scratchpad сессии>`.
Гейты записаны в 21:30 до работы. EVIDENCE заполнены 21:49 по `date`.

**Отступление по CHECK.** Права запрещают `python3 -c`. Проверки G2, G3, G5, G7, задуманные как `python3 -c`, выполнены теми же выражениями из скриптов-файлов `$S/chk_csv.py` и `$S/chk_prior.py --verdict`. Смысл и EXPECT не менялись.

## G1 — NSR_MECH.csv: точный заголовок
CHECK: head -1 $H/NSR_MECH.csv
EXPECT: dir,id,name,info_added,prior_rows,prior_files,verdict,diff_from_prior,pit_risk,data_needed
EVIDENCE: `dir,id,name,info_added,prior_rows,prior_files,verdict,diff_from_prior,pit_risk,data_needed` (код 0)

## G2 — не меньше 4 кандидатов на каждое из трёх направлений
CHECK: python3 -c "import csv;r=list(csv.DictReader(open('$H/NSR_MECH.csv')));import collections;c=collections.Counter(x['dir'] for x in r);print(sorted(c.items()));assert set(c)=={'1','2','3'} and min(c.values())>=4"
EXPECT: три направления 1, 2, 3, у каждого ≥ 4; код 0
EVIDENCE: `python3 $S/chk_csv.py G2` → `[('1', 7), ('2', 7), ('3', 6)]`, rc=0

## G3 — вердикты только из трёх допустимых значений, id уникальны, поля не пустые
CHECK: python3 -c "import csv;r=list(csv.DictReader(open('$H/NSR_MECH.csv')));assert all(x['verdict'] in ('повтор','частично','не проверено') for x in r);assert len({x['id'] for x in r})==len(r);assert all(all(v.strip() for v in x.values()) for x in r);print(len(r),'ok')"
EXPECT: «N ok», код 0
EVIDENCE: `python3 $S/chk_csv.py G3` → `20 ok`, rc=0

## G4 — каждый файл из prior_files существует (ссылки проверяемы)
CHECK: python3 скрипт $S/chk_prior.py: для каждой строки разбивает prior_files по «;», путь без «:строка/#якоря» проверяет os.path.exists от $R; печатает число путей и пропавшие
EXPECT: «missing 0», код 0
EVIDENCE: `python3 $S/chk_prior.py` → `paths 65 missing 0 []`, rc=0

## G5 — у каждой строки «повтор»/«частично» есть хотя бы один prior_file и непустое diff_from_prior; у «не проверено» prior_files содержит ближайшую проверку или «нет»
CHECK: python3 -c (см. $S/chk_prior.py, режим --verdict)
EXPECT: «verdict-consistency ok», код 0
EVIDENCE: `python3 $S/chk_prior.py --verdict` → `bad: []`, `verdict-consistency ok`, rc=0

## G6 — NSR_AUDIT.md: три раздела направлений, раздел «Рекомендация», вложение, четыре обязательные абляции, время счёта
CHECK: grep -c -E '^## (Направление 1|Направление 2|Направление 3|Рекомендация)' $H/NSR_AUDIT.md; grep -E -c 'А0|А1|А2|А3' $H/NSR_AUDIT.md; grep -c 'Вложение' $H/NSR_AUDIT.md; grep -c 'Время счёта' $H/NSR_AUDIT.md
EXPECT: 4; ≥ 4; ≥ 1; ≥ 1
EVIDENCE: `4`; `15`; `1`; `1` (21:48)

## G7 — все id из NSR_MECH.csv упомянуты в NSR_AUDIT.md (таблица и отчёт согласованы)
CHECK: python3 -c "import csv;t=open('$H/NSR_AUDIT.md').read();r=list(csv.DictReader(open('$H/NSR_MECH.csv')));m=[x['id'] for x in r if x['id'] not in t];print('missing',m);assert not m"
EXPECT: «missing []», код 0
EVIDENCE: `python3 $S/chk_csv.py G7` → `missing []`, rc=0

## G8 — цифры прежних рядов (Δ QLIKE, QLIKE), процитированные в отчёте, совпадают с исходными таблицами
CHECK: python3 $S/chk_nums.py — для списка пар (число из NSR_AUDIT.md, файл-источник) проверяет, что число есть в отчёте и в источнике
EXPECT: «nums ok N/N», код 0
EVIDENCE: `nums ok 26/26`, `bad: []`, rc=0. Первый прогон дал 25/26: в источнике `FEATURE_ABLATIONS.csv` я искал неверную подстроку `b2_f5,a9`; подстрока исправлена на `,0.00323` (единственное совпадение — строка `b2_f5`), число в отчёте не менялось.

## G9 — NSR_DATA.md: 16 разрешённых акций названы поимённо с источником определения; SBER и IMOEX — пути, колонки, покрытие, пропуски, расписание, PIT-обрезка
CHECK: grep -c -E '^## ' $H/NSR_DATA.md; python3 проверка: каждый путь в обратных кавычках с префиксом data/ или models_v2/ существует
EXPECT: ≥ 5 разделов; «paths missing 0»
EVIDENCE: `8`; `python3 $S/chk_data_paths.py` (пути data/, models_v2/, docs/ в NSR_DATA.md и NSR_AUDIT.md) → `paths 62 paths missing 0 []`, rc=0. Номера строк `fwd_src.py`, `mkt.py`, `hp_k23_world.py`, `feat.py` сверены `grep -n` и исправлены до записи EVIDENCE.

## G10 — покрытие в NSR_DATA.md перемерено командой в момент записи (числа дат SBER/IMOEX/16 акций совпадают с повторным счётом)
CHECK: python3 $S/cov.py --check (повторный счёт покрытия только метаданных/дат; сравнивает с числами в NSR_DATA.md)
EXPECT: «coverage match», код 0
EVIDENCE: `recomputed == cov.json: True | missing in NSR_DATA.md: []`, `coverage match`, rc=0. Первый прогон `--check` дал MISMATCH: ключи годов после JSON — строки, а в пересчёте — целые. Сравнение исправлено на `json.loads(json.dumps(res))`; числа не менялись.

## G11 — третье направление: признаки названы «OHLCV-прокси»; нет утверждений о наблюдаемом спреде/стакане/потоке заявок
CHECK: grep -c 'OHLCV-прокси' $H/NSR_AUDIT.md $H/NSR_MECH.csv; grep -n -i -E 'наблюда[а-я]* (спред|стакан)|поток[а-я]* заявок' $H/NSR_AUDIT.md $H/NSR_MECH.csv
EXPECT: ≥ 1 в каждом; вторая команда — только строки с отрицанием («не спред», «не стакан», «не поток заявок»)
EVIDENCE: NSR_AUDIT.md 7, NSR_MECH.csv 5; совпадения второй команды — только NSR_AUDIT.md:9 «они не являются наблюдаемым спредом, стаканом или потоком заявок» и :68 «Это не спред, не стакан и не поток заявок» (отрицания; перезапуск после последних правок)

## G12 — записи только в четыре файла владения (сравнение git status до/после)
CHECK: git status --porcelain --untracked-files=all > $S/git_after.txt; diff $S/git_before.txt $S/git_after.txt
EXPECT: добавлены ровно 4 строки `?? docs/otchety/harj_struct/{NSR_AUDIT.md,NSR_MECH.csv,NSR_DATA.md,GATES_NSR_AUDIT.md}`
EVIDENCE: diff — 5 добавленных строк: 4 файла владения и `?? docs/zadaniya/2026-11-12_harj_b10_close_blok.md`. Пятый файл — блок Ж-263, его записал дирижёр (mtime 21:35:44; мой первый файл — GATES в 21:30:38), я его только читал. `diff … | grep '^>' | grep -v 2026-11-12_harj_b10_close_blok.md` → ровно 4 строки владения. Изменённых (M) строк нет. Отклонение от буквального EXPECT — чужой файл; вынесено в отчёт.

## G13 — запрещённое не читалось: опционы, RVI, IV, `.env`, `test_locked/`
CHECK: РУЧНОЙ — чтение файлов не журналируется командой; самоотчёт + список путей, которые открывались (в отчёте), и проверка, что ни один не содержит rvi|option|opcion|iv_|implied|test_locked|.env
EXPECT: в списке открытых путей нет запрещённых шаблонов
EVIDENCE: РУЧНОЙ. Открывались: задания и блоки `docs/zadaniya/2026-11-12_*`, `docs/zadaniya/2026-10-26_r2_statusy_rychagov.md`, `2026-10-25_pereschet.md` (стр. 50–60), `2026-11-11_harj_fwd2_blok.md` (grep); `KANON_EXPRESS.md`, `templates/GATES.md`; отчёты `docs/otchety/harj_struct/S_*`, `harj_x1/W2…W9, W4_*, W8_*`, `HARJ_*`, `sber_h1_deep_v1/README_B2.md`, `FEATURE_ABLATIONS.csv`, `2026-10-26_d23.md`; журнал `docs/resheniya/resheniya.md` (поиск и строки); код `models_v2/` (s4/mkt, s4/prov4, s5/b2/feat*, s10/hp_k23_world, s12/v5_gs_*, s14/v7_0_seq, s17/fwd_src, fwd_k23, s18/c_*, r_walk, daily); данные — только столбцы begin/volume/value баров `data/iss_check/bars_10m_full`, `index_10m/IMOEX`, `data/fwd/*_m10`, колонки d/t_plus `rck.parquet`, date `calendar.parquet`, схемы parquet. Каталоги `data/iss_lead`, `iss_ext`, `iss_hist`, `iss_mix_2015_2019` — только список имён. Ни один путь не содержит rvi, option, opcion, iv_, implied, test_locked, .env. Оговорка: `models_v2/s4/prov4.py` в коде упоминает путь `prov.RVI` (хэш входов); файл RVI не открывался.

## G14 — рекомендация: один механизм, направление, база вложения (S-RCK или W5-G) названа с причиной; обоснование пропуска направлений выше
CHECK: grep -n -E 'Рекомендуемый механизм|База вложения|Почему не направление' $H/NSR_AUDIT.md
EXPECT: ≥ 3 строки
EVIDENCE: перезапуск после последних правок: `83:Рекомендуемый механизм`, `85:Почему не направление`, `111:База вложения` — 3 строки, код 0

## ABANDON (только с причиной; гейт не удалять и не переписывать)
нет

## Реестр
закрыто 14 из 14 (G13 — ручной; G12 — с вынесенной оговоркой о чужом файле дирижёра); ABANDON: 0; pending: 0

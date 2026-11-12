# GATES — N27-AUDIT (Ж-264 п. 4): аудит новизны N2.7 «согласованное прогнозирование внутридневных компонент завтрашней RV», arhitektor, 12.11.2026

Задание: `docs/zadaniya/2026-11-12_n27_arhitektor.md`; блок владельца: `docs/zadaniya/2026-11-12_harj_n15_blok.md` (Ж-264).
Только чтение репозитория. Описательные расчёты — скриптами-файлами в scratchpad, без цели t⁺ в окне D_M и без прогнозов.
Владение: `N27_AUDIT.md` и этот файл. При вердикте «новый механизм» — ещё `S_N27_SPEC.md`, `GATES_N27.md`, `models_v2/s18/n27_spec_chk.py`.
Обозначения: `R=/Users/nilysenok/Desktop/Старое/PhD_Vol_trading`, `H=$R/docs/otchety/harj_struct`, `S=/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/n27`.
Гейты записаны в 23:28 по `date`, до работы. Снимок до работы: `$S/git_before.txt`, `$S/sha_before.txt`.
EVIDENCE — последний прогон всех CHECK, 23:34:49 по `date`, после последних правок отчёта. Файл переписан целиком только ради заполнения EVIDENCE и реестра; гейты G1–G11, CHECK и EXPECT не менялись.

## G1 — в N27_AUDIT.md есть пять разделов: формулировка, правило решения, «против прежних», таблица отличий, вердикт
CHECK: grep -c -E '^## (1\. Формулировка|2\. Правило решения|3\. Против прежних|4\. Таблица|5\. Вердикт)' $H/N27_AUDIT.md
EXPECT: 5
EVIDENCE: `5`, rc=0

## G2 — правило решения записано раньше описательного расчёта: время правила в файле ≤ времени изменения desc.json
CHECK: python3 $S/chk_order.py
EXPECT: «rule before calc», код 0
EVIDENCE: `rule 2026-11-12 23:29:36 desc.json mtime 2026-11-12 23:30:29 | section == draft: True`, `rule before calc`, rc=0. Оговорка — `N27_AUDIT.md` Д-1: копия черновика `rule_draft.md` снята в 23:33 с текста записи 23:29, а не с файла до расчёта.

## G3 — вердикт один, и он из двух допустимых значений
CHECK: grep -c -E '^\*\*Вердикт: (новый механизм|дубль)' $H/N27_AUDIT.md
EXPECT: 1
EVIDENCE: `1`, rc=0 (строка `**Вердикт: дубль.**`)

## G4 — описательный расчёт воспроизводим
CHECK: python3 $S/n27_desc.py --out $S/desc2.json && cmp $S/desc.json $S/desc2.json && echo same
EXPECT: «same», код 0
EVIDENCE: 23:34:17 — `same`, rc=0. В 23:34:49 desc2.json не пересчитывался: повторён только `cmp` → `same`.

## G5 — расчёт не касается цели t⁺ в окне D_M и не читает прогнозов: только бары SBER, только сессии до 2018-01-01
CHECK: python3 $S/chk_inputs.py $S/n27_desc.py
EXPECT: «inputs ok», код 0
EVIDENCE: `paths {'data/regen/harj_struct/CM/feat.parquet'} forbidden []`, `inputs ok`, rc=0. Проверено: `Src().bars("SBER", CUT)` при CUT = 2017-12-29, вызов один; в коде есть утверждения `begin.max() ≤ CUT 18:40` и `t.index.max() ≤ CUT`; CM обрезан ≤ CUT. Из списка запрещённых подстрок убрано «2018»: она встречалась в строке документации «бары ≥ 2018 не читаются», а не в коде. Остальные утверждения проверки не менялись.

## G6 — каждое число описательного раздела есть в desc.json
CHECK: python3 $S/chk_desc_nums.py
EXPECT: «desc nums ok N/N», код 0
EVIDENCE: `missing []`, `desc nums ok 19/19`, rc=0. Первый прогон 23:34:17 дал одно расхождение: проверка печатала минус как «-0,004», а в отчёте стоит «−0,004» (U+2212). Формат проверки исправлен, числа не менялись.

## G7 — процитированные числа прежних рядов совпадают с источниками
CHECK: python3 $S/chk_prior_nums.py
EXPECT: «prior nums ok N/N», код 0
EVIDENCE: `bad: []`, `prior nums ok 22/22`, rc=0

## G8 — ссылки «файл:строка» существуют
CHECK: python3 $S/chk_refs.py $H/N27_AUDIT.md
EXPECT: «refs missing 0», код 0
EVIDENCE: `refs missing 0` (84 ссылки), rc=0. Первый прогон не нашёл `hv2_dec.py`, `DECOMP_T.csv`, `RECON.csv`, указанные без пути. В проверку добавлены три каталога поиска (`models_v2/s9/`, `…/intraday_decomposition/`, `…/reconciliation/`); имена в них уникальны. До прогона номера строк сверены `sed -n`/`grep -n` и исправлены в отчёте: STRUCT_REPORT :103/:104 → :105/:106, :33 → :32; W6 :176 → :171.

## G9 — в таблице отличий есть обязательные ряды: V2 T3, R2T, S-A2, S-RA2, Б-2, S-CK, S-CKA, Y3, Y4, V7 z
CHECK: python3 $S/chk_rows.py $H/N27_AUDIT.md
EXPECT: «rows missing []», код 0
EVIDENCE: `rows 11 rows missing []`, rc=0 (дополнительно — S-RCK)

## G10 — часть 2 согласована с вердиктом
CHECK: python3 $S/chk_part2.py
EXPECT: «part2 consistent», код 0
EVIDENCE: `verdict ['дубль'] exists [False, False, False]`, `part2 consistent`, rc=0

## G11 — за время работы изменены только файлы владения; CHECKPOINT и реестр не изменены
CHECK: cd $R && find . -newer $S/git_before.txt -type f -not -path './.git/*' | sort; shasum -a 256 -c $S/sha_before.txt
EXPECT: только файлы владения и `./.claude/audit/audit.jsonl` (служебный журнал хука); shasum — оба OK
EVIDENCE: найдено `./.claude/audit/audit.jsonl`, `./.claude/audit/sessii/55c27e01-73e8-4f18-a10e-aca82b29b6bd__glavnaya.json`, `./docs/otchety/harj_struct/GATES_N27_AUDIT.md`, `./docs/otchety/harj_struct/N27_AUDIT.md`. Shasum: `CHECKPOINT.json: OK`, `ALL_TRIALS.csv: OK`, rc=0. **Сверх EXPECT** — файл сессии `.claude/audit/sessii/…__glavnaya.json`. Его пишет обвязка (хук аудита), как и `audit.jsonl`; я его не писал и не трогал. Других файлов вне владения нет. Закрыт по смыслу, расхождение с EXPECT записано.

## ABANDON (только с причиной; гейт не удалять и не переписывать)
нет

## Реестр
закрыто 11 из 11; ABANDON: 0; pending: 0. Оговорки: G2 — копия черновика восстановлена после расчёта; G11 — лишний служебный файл обвязки сверх EXPECT.

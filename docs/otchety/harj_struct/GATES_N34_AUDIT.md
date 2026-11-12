# GATES — N34-AUDIT (Ж-264 п. 4): аудит новизны N3.4 «мультипликативное разложение RV = оборот × вариация на рубль (OHLCV-прокси)», arhitektor, 12.11.2026

Задание: `docs/zadaniya/2026-11-12_n34_arhitektor.md`; блок владельца: `docs/zadaniya/2026-11-12_harj_n15_blok.md` (Ж-264).
Только чтение репозитория. Описательные расчёты — скриптами-файлами в scratchpad, только сессии SBER до 2017-12-29, без цели t⁺ в окне D_M и без прогнозов.
Владение: `N34_AUDIT.md` и этот файл. При вердикте «новый механизм» — ещё `S_N34_SPEC.md`, `GATES_N34.md`, `models_v2/s18/n34_spec_chk.py`.
Обозначения: `R=/Users/nilysenok/Desktop/Старое/PhD_Vol_trading`, `H=$R/docs/otchety/harj_struct`, `S=/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/n34`.
Гейты записаны в 23:41 по `date`, до правила и до расчёта. Снимок до работы: `$S/git_before.txt` (git status --porcelain), `$S/sha_before.txt` (CHECKPOINT.json, ALL_TRIALS.csv) — 23:37:07.
Порядок (задание п. 2): (а) раздел 2 «Правило решения» записан в `N34_AUDIT.md` со временем по `date`; (б) сразу снимок `$S/rule_snapshot.md` скриптом `$S/snap.py`, sha256 и время — в EVIDENCE G0; (в) только потом `$S/n34_desc.py`.
EVIDENCE G0 записан в 23:42, сразу после снимка и до расчёта. EVIDENCE G1–G12 — прогон всех CHECK в 23:48:41 по `date`. Файл переписан целиком только ради EVIDENCE и реестра; гейты, CHECK и EXPECT не менялись. После прогона в `N34_AUDIT.md` изменено только время составления в шапке (23:55 → 23:49); перепроверка — последний абзац.

## G0 — снимок правила снят до расчёта (заполняется сразу после записи правила)
CHECK: python3 $S/snap.py --show
EXPECT: печать sha256 снимка и времени его записи; файла `$S/desc.json` в момент снимка нет
EVIDENCE: правило записано 23:41:29 (время из `date` перед записью); снимок `python3 $S/snap.py` — `snapshot written 2026-11-12 23:41:59.559053; sha256 86763989c25a7a33f16dd95499766a51785d6c6d9e6fc6656c6b58bb2c057f85; bytes 5689; desc.json existed at snapshot: False`, rc=0. Скрипт расчёта `n34_desc.py` в этот момент ещё не написан.

## G1 — в N34_AUDIT.md пять разделов: формулировка, правило решения, «против прежних», таблица отличий, вердикт
CHECK: grep -c -E '^## (1\. Формулировка|2\. Правило решения|3\. Против прежних|4\. Таблица отличий|5\. Вердикт)' $H/N34_AUDIT.md
EXPECT: 5
EVIDENCE: `5`, rc=0

## G2 — порядок «правило → снимок → расчёт»: sha снимка = sha раздела 2 итогового файла; время снимка < mtime desc.json; время правила в заголовке раздела 2 < mtime desc.json
CHECK: python3 $S/chk_order.py
EXPECT: «order ok», код 0
EVIDENCE: sha раздела = sha снимка = sha журнала снимка = `86763989…7f85`; `rule 2026-11-12 23:41:29 | snapshot log 23:41:59.559053 | snapshot mtime 23:41:59.558992 | n34_desc.py mtime 23:42:53.464943 | desc.json mtime 23:42:56.981847`; `order ok`, rc=0. Дополнительно сверено: скрипт расчёта написан после снимка.

## G3 — вердикт ровно один и из трёх допустимых значений
CHECK: grep -c -E '^\*\*Вердикт: (новый механизм|дубль|техническое условие ложно)' $H/N34_AUDIT.md
EXPECT: 1
EVIDENCE: `1`, rc=0 (строка `**Вердикт: техническое условие ложно.**`)

## G4 — описательный расчёт воспроизводим
CHECK: python3 $S/n34_desc.py --out $S/desc2.json && cmp $S/desc.json $S/desc2.json && echo same
EXPECT: «same», код 0
EVIDENCE: `same`, rc=0 (stdout прогона — в `$S/run2.log`). В stderr — `RuntimeWarning … encountered in matmul`: причина названа и воспроизведена (`$S/chk_matmul.py`, numpy 2.0.2 + Accelerate, флаги на конечных случайных данных, `@` = `einsum` до 1,8·10⁻¹⁵), `N34_AUDIT.md` Д-5.

## G5 — расчёт не касается цели t⁺ в окне D_M и прогнозов: только бары SBER через `Src().bars("SBER", 2017-12-29)`, без файлов прогнозов, реестра, CHECKPOINT, опционов и RVI
CHECK: python3 $S/chk_inputs.py $S/n34_desc.py
EXPECT: «inputs ok», код 0
EVIDENCE: `paths set() forbidden [] writes ['write_text']`, `inputs ok`, rc=0 (единственная запись — `--out` в scratchpad; `read_parquet`/`read_csv` в коде нет; утверждения `begin.max() ≤ CUT 18:40` и `dd.index.max() ≤ CUT` есть)

## G6 — каждое число описательного раздела (3.3) есть в desc.json, включая экран единиц
CHECK: python3 $S/chk_desc_nums.py
EXPECT: «desc nums ok N/N», код 0
EVIDENCE: `missing []`, `numbers in 3.3 not from desc.json: []`, `desc nums ok 31/31`, rc=0. Первый прогон (23:4x) нашёл одно число «+3,24» вне ожидаемых записей: знак «+» в смысле «улучшение» противоречил соглашению «минус — лучше». Исправлен текст отчёта («улучшает HAR на 3,24 % MSE»); проверка не менялась.

## G7 — процитированные числа прежних рядов совпадают с источниками
CHECK: python3 $S/chk_prior_nums.py
EXPECT: «prior nums ok N/N», код 0
EVIDENCE: `bad: []`, `prior nums ok 31/31`, rc=0. Первый прогон: одна пара проверки искала в отчёте «Числа сделок нет» с заглавной буквы, а в отчёте — «числа сделок в данных нет». Исправлена подстрока отчёта в самой проверке; источник и отчёт не менялись.

## G8 — ссылки «файл:строка» существуют
CHECK: python3 $S/chk_refs.py $H/N34_AUDIT.md
EXPECT: «refs missing 0», код 0
EVIDENCE: `refs checked 95 missing []`, `refs missing 0`, rc=0. Первый прогон не разрешил `rule_snapshot.md` без пути (файл scratchpad): в отчёте исправлено на `<sp>/rule_snapshot.md`. Содержимое процитированных строк сверено `sed -n` до прогона; при сверке исправлено `S_C_SPEC.md:67` → `:68`.

## G9 — в таблице отличий есть обязательные ряды задания: N3.1, N3.3 (Д23.4), V6 s7, V7 vol_rel, Y3 φ4, F5, W4, S-CK/S-CD, N1.6
CHECK: python3 $S/chk_rows.py $H/N34_AUDIT.md
EXPECT: «rows missing []», код 0
EVIDENCE: `rows 12 rows missing []`, rc=0 (дополнительно — W9B1, N3.2 / V6 C, E, S-RCD)

## G10 — часть 2 согласована с вердиктом (спецификация и её файлы есть тогда и только тогда, когда вердикт «новый механизм»)
CHECK: python3 $S/chk_part2.py
EXPECT: «part2 consistent», код 0
EVIDENCE: `verdict ['техническое условие ложно'] exists [False, False, False] other n34 files []`, `part2 consistent`, rc=0

## G11 — величины направления 3 названы OHLCV-прокси; слова «спред», «стакан», «поток заявок» встречаются только в отрицании
CHECK: python3 $S/chk_terms.py $H/N34_AUDIT.md
EXPECT: «terms ok», код 0
EVIDENCE: `hits [8] bad [] OHLCV-прокси count 6`, `terms ok`, rc=0. Первый прогон дал ложное срабатывание на «распределение» (содержит «спред»); в проверке добавлена граница слова `\b`, отчёт не менялся.

## G12 — за время работы изменены только файлы владения; CHECKPOINT и реестр не изменены
CHECK: cd $R && find . -newer $S/git_before.txt -type f -not -path './.git/*' | sort; shasum -a 256 -c $S/sha_before.txt
EXPECT: только файлы владения и служебные файлы обвязки `./.claude/audit/…`; shasum — оба OK
EVIDENCE: `./.claude/audit/audit.jsonl`, `./docs/otchety/harj_struct/GATES_N34_AUDIT.md`, `./docs/otchety/harj_struct/N34_AUDIT.md`; `CHECKPOINT.json: OK`, `ALL_TRIALS.csv: OK`, rc=0

## ABANDON (только с причиной; гейт не удалять и не переписывать)
нет

## Реестр
закрыто 13 из 13 (G0–G12); ABANDON: 0; pending: 0. Оговорки: G6, G7, G8, G11 — первые прогоны падали; исправлены текст отчёта (G6, G8) или подстрока/регулярное выражение проверки (G7, G11), каждое — записано в EVIDENCE.

Перепроверка после правки шапки и записи EVIDENCE (23:49:27 по `date`): G1 `5`; G2 `order ok`; G3 `1`; G6 `desc nums ok 31/31`; G7 `prior nums ok 31/31`; G8 `refs missing 0`; G9 `rows missing []`; G10 `part2 consistent`; G11 `terms ok`; G12 — те же три файла, оба shasum OK. G0, G4, G5 от шапки отчёта не зависят и не повторялись.

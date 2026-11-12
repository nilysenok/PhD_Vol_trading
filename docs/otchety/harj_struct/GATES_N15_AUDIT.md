# GATES — N15-AUDIT (Ж-264 п. 2–4): аудит новизны N1.5 «системный против собственного шока SBER», arhitektor, 12.11.2026

Задание: `docs/zadaniya/2026-11-12_n15_arhitektor.md`; блок владельца: `docs/zadaniya/2026-11-12_harj_n15_blok.md` (Ж-264).
Только чтение репозитория; описательные расчёты — скриптами-файлами в scratchpad, без цели t⁺ и без прогнозов.
Владение: `N15_AUDIT.md`, этот файл; при вердикте «новый механизм» — ещё `S_N15_SPEC.md`, `GATES_N15.md`, `models_v2/s18/n15_spec_chk.py`.
Обозначения: `R=/Users/nilysenok/Desktop/Старое/PhD_Vol_trading`, `H=$R/docs/otchety/harj_struct`, `S=/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/n15`.
Гейты записаны 23:10 по `date` до работы. Снимок до работы: `$S/git_before.txt` (git status --porcelain), `$S/sha_before.txt` (CHECKPOINT.json, ALL_TRIALS.csv).
EVIDENCE заполнены 23:24–23:26 по `date`; G1–G9 — один прогон 23:23:57 (G6 повторён после правки подстроки источника, см. G6). G11 добавлен после G10, G10 не переписан.

## G1 — N15_AUDIT.md: четыре обязательных раздела задания (формулировка; против разложения C; против K7, Graph-Score, N1.6, ZB/ZC/ZE, W5/W8-G; вердикт)
CHECK: grep -c -E '^## (1\. Формулировка|2\. Против разложения|3\. Против прежних рядов|4\. Вердикт)' $H/N15_AUDIT.md
EXPECT: 4
EVIDENCE: `4`, rc=0

## G2 — вердикт ровно один и из двух допустимых значений
CHECK: grep -c -E '^\*\*Вердикт: (новый механизм|дубль)' $H/N15_AUDIT.md
EXPECT: 1
EVIDENCE: `1`, rc=0 (строка `**Вердикт: дубль.**`)

## G3 — описательный расчёт из сохранённых данных выполнен скриптом-файлом и воспроизводим (повторный запуск даёт тот же JSON)
CHECK: python3 $S/n15_desc.py --out $S/desc2.json && cmp $S/desc.json $S/desc2.json && echo same
EXPECT: «same», код 0
EVIDENCE: `same`, rc=0 (прогон ≈ 14 с; desc.json — третий прогон 23:22, после добавления доли IMOEX по годам)

## G4 — расчёт не читает цель t⁺ и прогнозы: скрипт читает только разрешённые входы (C_sessions, бары дня d через код C, состояние X1 e_d/s, feat CM) и не использует колонок/файлов прогнозов
CHECK: python3 $S/chk_inputs.py $S/n15_desc.py
EXPECT: «inputs ok», код 0
EVIDENCE: пути ⊆ {C_sessions, CM/feat, x1 архив, x1 новый}; запрещённых подстрок (t_plus, SEALED, ALL_TRIALS, CHECKPOINT, rck.parquet, w5g, cfg8, inp.rv, to_parquet, to_csv) — []; x1 — `columns=["d", "s"]`; CM — `["c", "c_m", "p", "p_m"]`; `inputs ok`, rc=0

## G5 — каждое число описательного раздела 2 в N15_AUDIT.md есть в desc.json (отчёт согласован с расчётом)
CHECK: python3 $S/chk_desc_nums.py
EXPECT: «desc nums ok N/N», код 0
EVIDENCE: `missing []`, `desc nums ok 74/74`, rc=0. Первый прогон упал на сверке фразы правила: в проверке «условие …» со строчной, в отчёте — с прописной; подстрока проверки сокращена до ««дубль по информации» **не выполнено**», числа не менялись

## G6 — числа прежних рядов, процитированные в N15_AUDIT.md, совпадают с исходными таблицами/отчётами
CHECK: python3 $S/chk_prior_nums.py
EXPECT: «prior nums ok N/N», код 0
EVIDENCE: `bad: []`, `prior nums ok 31/31`, rc=0 (повтор 23:24). Прогон 23:23:57 дал две ошибки — обе в подстроках источника в самой проверке: `th_p1,q99,0.06277` (в источнике 0.0627696…, в отчёте верно округлено до 0,0628) и `| ZB | +0,03 |` (в источнике `| ZB | +0,03 % |`, `W6_EXHAUSTION.md:187`). Подстроки исправлены, числа в отчёте не менялись

## G7 — ссылки «файл:строка» в таблице раздела 3 существуют (путь есть, номер строки ≤ длины файла)
CHECK: python3 $S/chk_refs.py $H/N15_AUDIT.md
EXPECT: «refs missing 0», код 0
EVIDENCE: `refs checked 86 missing []`, `refs missing 0`, rc=0. Ранний прогон нашёл ссылку без пути `de_e1_state.py:33–44` (Д-2) — исправлена на `models_v2/s15/de_e1_state.py:33–44`; до прогона номера строк сверены `grep -n`/`sed -n` (исправлены S_C_DATA :21→:19, :24→:45, S_C_WHY :45→:40)

## G8 — таблица раздела 3 покрывает обязательные прежние ряды: S-CK, S-RCK, S-RCD, S-C7, K7, Graph-Score, N1.6, ZB, ZC, ZE, W5-G, W8-G
CHECK: python3 $S/chk_rows.py $H/N15_AUDIT.md
EXPECT: «rows missing []», код 0
EVIDENCE: `rows 13 rows missing []`, rc=0 (S-CK, S-RCK, S-RCD, S-C7, K7 V3, Graph-Score, N1.6, ZB0, ZB, ZC, ZE, W5-G, W8-G)

## G9 — часть 2 согласована с вердиктом: «дубль» ⇒ файлов S_N15_SPEC.md, GATES_N15.md, n15_spec_chk.py нет; «новый механизм» ⇒ есть все три
CHECK: python3 $S/chk_part2.py
EXPECT: «part2 consistent», код 0
EVIDENCE: `verdict ['дубль'] exists [False, False, False]`, `part2 consistent`, rc=0

## G10 — вне владения ничего не записано; CHECKPOINT и реестр не изменены
CHECK: git status --porcelain > $S/git_after.txt; diff $S/git_before.txt $S/git_after.txt; shasum -a 256 -c $S/sha_before.txt
EXPECT: в diff только строки `?? docs/otchety/harj_struct/N15_AUDIT.md`, `?? docs/otchety/harj_struct/GATES_N15_AUDIT.md` (и файлы части 2 при «новом»); shasum: оба OK
EVIDENCE: 23:24:31 — diff **пуст**; `CHECKPOINT.json: OK`, `ALL_TRIALS.csv: OK`, rc=0. Пустой diff — подмножество ожидаемого, но двух строк в нём нет, и это надо объяснить. На ветке `gl3-r6-h5-dev` каталог `docs/otchety/harj_struct/` не отслеживается целиком, и porcelain сворачивает его в одну строку `?? docs/otchety/harj_struct/` (строка 1609 снимка до работы). Поэтому новые файлы внутри каталога в diff не видны. `git status --porcelain --untracked-files=all docs/otchety/harj_struct/ | grep -i n15` → ровно `?? …/GATES_N15_AUDIT.md`, `?? …/N15_AUDIT.md`. Вывод совпал с EXPECT по смыслу, но не по форме, поэтому добавлен более строгий G11.

## G11 — (добавлен после G10) за время работы в репозитории изменены только файлы владения
CHECK: cd $R && find . -newer $S/git_before.txt -type f -not -path './.git/*' | sort
EXPECT: `./docs/otchety/harj_struct/GATES_N15_AUDIT.md`, `./docs/otchety/harj_struct/N15_AUDIT.md` и служебный журнал хука `./.claude/audit/audit.jsonl` (его пишет обвязка на каждую команду, не агент)
EVIDENCE: 23:24 — ровно три строки: `./.claude/audit/audit.jsonl`, `./docs/otchety/harj_struct/GATES_N15_AUDIT.md`, `./docs/otchety/harj_struct/N15_AUDIT.md`; rc=0. `__pycache__` в `models_v2/` не появился.

## ABANDON (только с причиной; гейт не удалять и не переписывать)
нет

## Реестр
закрыто 11 из 11; ABANDON: 0; pending: 0. Оговорка: G10 закрыт по смыслу, форма вывода объяснена выше, строгая проверка — G11.

# GATES — N36-AUDIT (Ж-265): шоки совокупного оборота 16 акций — проверка по коду, условие запуска, далее спецификация или новые гипотезы; arhitektor, 13.11.2026

Задание: `docs/zadaniya/2026-11-13_n36_arhitektor.md`; блок владельца: `docs/zadaniya/2026-11-13_harj_n36_blok.md` (Ж-265).
Только чтение репозитория. Расчёты — скриптами-файлами в scratchpad, только бары до 2017-12-29, без цели t⁺ в окне D_M и без прогнозов гибрида.
Владение: `N36_AUDIT.md`, этот файл; при «условие истинно» — `S_N36_SPEC.md`, `GATES_N36.md`, `models_v2/s18/n36_spec_chk.py`; при «ложно» или «дубль» — `NSR2_HYPOTHESES.md`.
Обозначения: `R=/Users/nilysenok/Desktop/Старое/PhD_Vol_trading`, `H=$R/docs/otchety/harj_struct`, `S=/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/n36`.
Гейты записаны в 01:11 по `date`, до работы. Снимок до работы (01:09:40): `$S/git_before.txt`, `$S/sha_before.txt`.
Порядок: раздел 1 (код) → раздел 2 (правило) в `N36_AUDIT.md` → снимок `$S/snap.py` (sha256, время — EVIDENCE G0) → только потом `$S/n36_desc.py`.
EVIDENCE G0 записан в 01:14, сразу после снимка, до расчёта. EVIDENCE G1–G13 — прогон всех CHECK в 01:26:18 по `date`. После прогона изменено только время составления в шапках двух документов; перепроверка — в конце файла. Файл переписан целиком только ради EVIDENCE и реестра; гейты, CHECK и EXPECT не менялись.

## G0 — снимок правила снят до расчёта
CHECK: python3 $S/snap.py --show
EXPECT: sha256 и время снимка; `desc.json` в момент снимка не было
EVIDENCE: правило записано 01:13:10 (время из `date` перед записью); `python3 $S/snap.py` — `snapshot written 2026-11-13 01:14:22.652709; sha256 7d588f76b13da8bec4d5b4011e72f6fe7c84e9cabda6629790a0e897a72cea98; bytes 6320; desc.json existed at snapshot: False`, rc=0. Скрипт расчёта `n36_desc.py` в этот момент не написан. Первая попытка получить `snap.py` командой `sed > файл` отклонена хуком, ничего не выполнилось (`N36_AUDIT.md`, «Своя ошибка»).

## G1 — проверка по коду: каждый из рядов K2, K3, X1 (cfg8, энкодер V7), S-RCK, C, V6 s7, Y3, W4, F5, панельный гибрид V3/V4 — есть строка таблицы раздела 1 с доказательством путь:строка
CHECK: python3 $S/chk_code_rows.py
EXPECT: «code rows ok 11/11», код 0
EVIDENCE: `rows 11 missing [] no cite [] itog True`, `code rows ok 11/11`, rc=0

## G2 — утверждения раздела 1 воспроизводятся grep-ом по коду: каждая цитата «путь:строка — подстрока» есть в указанной строке файла; сплошной поиск объёма/оборота по `models_v2/` перечислен в отчёте
CHECK: python3 $S/chk_code_cites.py
EXPECT: «code cites ok N/N», код 0
EVIDENCE: `code cites ok 37/37`, `unexpected []`, rc=0. Модули, где бары читают `volume`/`value`: hp_har (порча баров теста), hp_inv, hp_port, v6_1_feat, v6_1b_sig, v6_2_q, v6_3_r, v7_0_seq, x1_w4_feat, b2/feat, b2/feat_day — все упомянуты в разделе 1. Первый прогон дал две находки. (1) Номер строки цикла пула в `c_data.py` в отчёте был `:84–85`, верно `:85–86` — исправлено в разделе 1 после расчёта; раздел 2 не затронут. (2) Совпадения `["value"]` в `t_data.py`, `b10_null.py`, `b10_comp.py` — столбец служебных таблиц, не бары; это проверено чтением строк, и проверка явно их исключает. В строку V6 после первого прогона добавлены стадии C, E, Σ и единственный загрузчик SBER (`load_inputs`).

## G3 — порядок «правило → снимок → расчёт»: sha раздела 2 итогового файла = sha снимка; время правила < время снимка < mtime скрипта расчёта < mtime desc.json
CHECK: python3 $S/chk_order.py
EXPECT: «order ok», код 0
EVIDENCE: sha раздела = снимка = журнала = `7d588f76…ea98`; `rule 01:13:10 | snapshot 01:14:22.652709 | n36_desc.py mtime 01:15:29.834162 | desc.json mtime 01:15:36.800110`; `order ok`, rc=0

## G4 — расчёт воспроизводим
CHECK: python3 $S/n36_desc.py --out $S/desc2.json && cmp $S/desc.json $S/desc2.json && echo same
EXPECT: «same», код 0
EVIDENCE: `same`, rc=0 (прогон с `-W ignore`: предупреждения numpy `… in matmul` — ложные флаги BLAS Accelerate, причина воспроизведена, `N36_AUDIT.md` Д-4)

## G5 — расчёт читает только бары SBER, 16 акций и IMOEX через `Src().bars(…, 2017-12-29)`; без прогнозов, реестра, CHECKPOINT, опционов, RVI; пишет только `--out`
CHECK: python3 $S/chk_inputs.py $S/n36_desc.py
EXPECT: «inputs ok», код 0
EVIDENCE: `n36_desc.py paths set() forbidden [] writes ['write_text', 'write_text'] bars calls ['"SBER", CUT', 't, CUT', '"IMOEX", CUT']`; `diag_base.py … writes [] bars calls [… N.CUT …]`; `inputs ok`, rc=0 (две записи `write_text` — ветка остановки по Д1 и основная, обе в `--out`)

## G6 — проверка сдвига нового ряда (Д1) выполнена и записана первой строкой раздела 3.3
CHECK: python3 $S/chk_desc_nums.py --shift-only
EXPECT: «shift line ok», код 0
EVIDENCE: `shift line ok`, rc=0 (argmax s = 0 во всех четырёх проверках: SBER и IMOEX, уровни и приращения)

## G7 — каждое число раздела 3.3 есть в desc.json; вердикт условия выведен из desc.json по правилу
CHECK: python3 $S/chk_desc_nums.py
EXPECT: «desc nums ok N/N», код 0
EVIDENCE: `desc nums ok 41/41`, `numbers not from desc/diag: []`, rc=0. Числа разбора базы взяты из `$S/diag.txt` (вывод `diag_base.py`). Первые прогоны падали на ошибках самой проверки, текст отчёта не менялся: формат 1.0 → «1»; «754 дней» вместо «754 дня»; знак «+» перед числом.

## G8 — числа прежних рядов, процитированные в N36_AUDIT.md (и в NSR2_HYPOTHESES.md, если он есть), совпадают с источниками
CHECK: python3 $S/chk_prior_nums.py
EXPECT: «prior nums ok N/N», код 0
EVIDENCE: `prior nums ok 21/21`, rc=0. Первый прогон: подстрока проверки для Б7 не совпадала с формулировкой документа — исправлена подстрока проверки. До прогона при сверке исправлен текст Г1: «рынок даёт треть вклада» было неверным пересказом `README_B2.md:30` (там — доля IMOEX); заменено цитатой «без рынка +0,0084 к QLIKE».

## G9 — ссылки «файл:строка» существуют (в обоих документах)
CHECK: python3 $S/chk_refs.py $H/N36_AUDIT.md && python3 $S/chk_refs_opt.py
EXPECT: «refs missing 0» для каждого существующего документа, код 0
EVIDENCE: `N36_AUDIT.md refs checked 54 missing []`, `NSR2_HYPOTHESES.md refs checked 88 missing []`, rc=0. Первый прогон не разрешал голые имена файлов scratchpad (`desc.json`, `snap.py`) — в проверку добавлен поиск в `$S`. До прогона исправлены номера строк: `mkt.py:60–64` → `:66–70`, `:66–69` → `:81–84`.

## G10 — ровно один вердикт из трёх; выход согласован с вердиктом (спецификация ⇔ «условие истинно»; NSR2_HYPOTHESES.md ⇔ «ложно» или «дубль»)
CHECK: python3 $S/chk_part3.py
EXPECT: «part3 consistent», код 0
EVIDENCE: `verdict ['условие ложно'] rule.T False spec files [False, False, False] other n36 [] NSR2 True`, `part3 consistent`, rc=0

## G11 — при «ложно/дубль»: NSR2_HYPOTHESES.md содержит карту проверенного (все ряды из задания) и 5–8 гипотез, у каждой — механизм, данные, отличие со ссылками, условие запуска до 2018, масштаб «оценка», риски; ранжирование; запрещённых данных нет. При «истинно»: гейт закрывается проверкой спецификации `n36_spec_chk.py`
CHECK: python3 $S/chk_hyp.py
EXPECT: «hyp ok» (или «spec ok»), код 0
EVIDENCE: `map missing [] | hyps [Г1…Г7] | bad {} | ranked [Г1, Г2, Г3, Г4, Г6, Г5, Г7] | forbidden lines []`, `hyp ok`, rc=0. Первый прогон: у Г2 в условии не была явно названа граница данных до 2018 — в текст Г2 добавлено «бары SBER до 2017-12-29, пары внутри 2015–2017».

## G12 — OHLCV-прокси: «спред», «стакан», «поток заявок» только в отрицании
CHECK: python3 $S/chk_terms.py
EXPECT: «terms ok», код 0
EVIDENCE: `N36_AUDIT.md hits [8] bad [] OHLCV-прокси 3`, `NSR2_HYPOTHESES.md hits [5] bad [] OHLCV-прокси 2`, `terms ok`, rc=0. Первый прогон: в NSR2 «OHLCV-прокси» встречалось один раз при пороге проверки ≥ 2. В данные Г1 добавлено «диапазон бара — OHLCV-прокси внутрибарной вариации»; порог не менялся.

## G13 — изменены только файлы владения; CHECKPOINT и реестр не изменены
CHECK: cd $R && find . -newer $S/git_before.txt -type f -not -path './.git/*' | sort; shasum -a 256 -c $S/sha_before.txt
EXPECT: только файлы владения и служебные `./.claude/audit/…`; shasum — оба OK
EVIDENCE: `./.claude/audit/audit.jsonl`, `./.claude/audit/sessii/55c27e01-…__glavnaya.json` (служебные, пишет обвязка), `GATES_N36_AUDIT.md`, `N36_AUDIT.md`, `NSR2_HYPOTHESES.md`; `CHECKPOINT.json: OK`, `ALL_TRIALS.csv: OK`, rc=0

## ABANDON (только с причиной; гейт не удалять и не переписывать)
нет

## Реестр
закрыто 14 из 14 (G0–G13); ABANDON: 0; pending: 0. Оговорки: у G2, G7, G8, G9, G11, G12 первые прогоны падали. Исправлены текст отчёта (номера строк, пересказ, явная граница данных Г2, одна фраза Г1) или ошибки самих проверок (формат чисел, подстроки, поиск в scratchpad); каждое исправление записано в EVIDENCE. Пороги и EXPECT не менялись.

Перепроверка после правки шапок и записи EVIDENCE (01:27:12 по `date`): G1 `code rows ok 11/11`; G2 `code cites ok 37/37`; G3 `order ok`; G6 `shift line ok`; G7 `desc nums ok 41/41`; G8 `prior nums ok 21/21`; G9 `refs missing 0` (оба документа); G10 `part3 consistent`; G11 `hyp ok`; G12 `terms ok`; G13 — те же пять файлов, оба shasum OK. G0, G4, G5 от шапок не зависят и не повторялись.

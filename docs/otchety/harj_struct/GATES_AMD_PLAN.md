# GATES — AMD-PLAN: план локализации подавления сигнала в синтетике К2 (Ж-269 п. 1–2), arhitektor, 14.11.2026 (записано 08:51 по `date`, до правки `AMD_PLAN.md`; EVIDENCE — 09:02–09:03)

Задание: `docs/zadaniya/2026-11-14_amd_arhitektor.md`; блок Ж-269 (`docs/zadaniya/2026-11-14_harj_k2t_blok.md`). `<sp>` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/amd`.
Пробы до записи гейтов (08:45–08:50, только scratchpad, синтетика): `amd_a1.py`, `amd_a2.py`, `amd_probe.py AM 0`. Снимок sha256 защищённых файлов — `<sp>/hashes.json` (08:51, 59 файлов).

## G1 — префикс AMD свободен до записи плана
CHECK: `python3 <sp>/guard_chk.py --prefix` (до записи); после — `--prefix --after` (свои три файла допущены)
EXPECT: `PREFIX FREE`, код 0 (нет `models_v2/s18/amd_*.py`, `tests/test_s18_amd_*`, `docs/otchety/harj_struct/AMD_*`, `GATES_AMD*`, ключей `S.AMD*` в CHECKPOINT, строк AMD в ALL_TRIALS)
EVIDENCE: 08:51 (до записи плана): `PREFIX FREE`, rc=0; 09:02 `--prefix --after`: `PREFIX FREE`, rc=0

## G2 — мир синтетики собран без колонки rv и воспроизводит g_s(0) из `S_AM_SYN.csv` побитно
CHECK: `python3 -W ignore <sp>/amd_verify.py --world`
EXPECT: `WORLD OK` (g_s(0) = 0.0027506422160194213 побитно; lnf0 = `Ctx.lnf0` побитно; ни одного чтения parquet с колонкой rv; запрос rv — отказ сторожа), код 0
EVIDENCE: 09:02: `READ_LOG: 5 чтений, колонки rv нет: True`, `WORLD OK`, rc=0. Первый прогон (между 08:51 и 08:56) — FAIL: `pd.read_csv` без `dtype=str` терял последний знак `A.g_s.0`; исправлено чтением строкой. lnf0 = `Ctx.lnf0` побитно — строка G4 (`lnf0 ctx = мир amd побитно: True; max |Δ| 0.0e+00`)

## G3 — числа, установленные без счёта процедуры (π, ŝ, Фишер, сжатие, популяционные оптимумы), равны пересчёту и тексту плана
CHECK: `python3 -W ignore <sp>/amd_verify.py --numbers`
EXPECT: `NUMBERS OK n/n` (каждое число таблицы разд. 2 `AMD_PLAN.md` пересчитано и совпало с текстом до объявленного округления), код 0
EVIDENCE: 09:02: `NUMBERS OK 67/67`, rc=0 (вывод — `<sp>/numbers.txt`, записан перенаправлением `>` в scratchpad — отступление от «файлы — только Write/Edit», см. отчёт)

## G4 — проба времени: один проход прежней процедуры на синтетике, окно без колонки rv
CHECK: `python3 -W ignore <sp>/amd_probe.py AM 0`
EXPECT: печать времени прохода (с) и доли λ* по месяцам; `lnf0 ctx = мир amd побитно: True`, код 0
EVIDENCE: 09:02: `AM r=0: проход 6.7 с; Q 0.24566, Q_fr 0.24712, Q(F⁰) 0.24744; месяцев 75`; `λ* {0.1: 0.68, 0.0: 0.147, 0.01: 0.133, 0.001: 0.04}`; последний месяц γ̂ = (0.026, 0.015), λ* 0.1; rc=0. Ступень с фиксированным λ (`amd_probe_fixed.py plain 0`, `R 0.1`; 08:56): подгонка 1,1 / 0,4 с, сборка и слои 0,2 / 0,3 с

## G5 — ссылки файл:строка плана существуют и содержат названный элемент
CHECK: `python3 <sp>/cites_chk.py`
EXPECT: `CITES OK n/n`, код 0
EVIDENCE: 09:02: `CITES OK 23/23`, rc=0

## G6 — план содержит все требуемые разделы и мутации
CHECK: `python3 <sp>/sections_chk.py`
EXPECT: `SECTIONS OK` (причины 1–5, лестница, перестановка, правило отнесения, мера, ожидание, листы, 5 обязательных мутаций, время, гейты листов в `GATES_AMD.md`), код 0
EVIDENCE: 09:02: `SECTIONS OK (план 27, гейты 10, pending 17)`, rc=0

## G7 — защищённые файлы не менялись (S_AM_*, am_*.py, R, реестр, CHECKPOINT, AM/*.parquet)
CHECK: `python3 <sp>/guard_chk.py --verify`
EXPECT: `UNCHANGED 59/59`, код 0
EVIDENCE: 09:03: `UNCHANGED 59/59`, rc=0

## ABANDON (только с причиной; гейт не удалять и не переписывать)

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0. Гейты листов (`GATES_AMD.md`, 17) — у исполнителей, все pending.

# GATES — W8, команда V (Ж-285 п. 3, признак A_t), стадия А: проверка точного дубля, 16.11.2026 23:13 (по `date`)

Задание: `docs/zadaniya/2026-11-16_w8_paket.md` («Общее», «Раздел V»); блок `docs/zadaniya/2026-11-16_harj_tri_pilota_blok.md`.
Правило координатора: «первым делом — проверка точного дубля против Y, H, V7, Г3 и прежних признаков пути (V6 площади Леви); если A_t уже был тем же каналом — DIFF.md с формулой и прежним результатом и остановка без кода».
Scratchpad: `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w8/v/`.
Seeds разработки (объявлены до запуска, ≥ 60000, не из виденных 60693, 62942, 68981 и не из 52000–56999): **61101, 61102, 61103, 61104**. Других seeds команда V не использует; 56000–56999 не трогаются.

## G1 — алгебраическое тождество A_t = 2·a_PV (V6 Σ) записано в DIFF.md с выводом
CHECK: `grep -c "A_t = 2·a_PV" docs/otchety/harj_struct/W8/V/DIFF.md`
EXPECT: ≥ 1
EVIDENCE: 23:15:43 — `1` (rc 0)

## G2 — численная сверка тождества на синтетике (seeds 61101–61104): прямая формула A_t (двойная сумма i<j) против 2·`v6_1b_sig.areas(increments(r, vol))[P, V]`, разные n (2…53), пропуски баров, обращение времени и перестановка
CHECK: `PYTHONPATH=. python3 -W ignore <scratch>/w8/v/ident.py > <scratch>/w8/v/ident.txt; tail -3 <scratch>/w8/v/ident.txt`
EXPECT: `max rel diff` ≤ 1e-12; обращение времени: A_t → −A_t; перестановка меняет A_t и не меняет RV; итог `IDENT OK`
EVIDENCE: 23:15:27, rc 0, `ident2.txt` = `ident.txt` (cmp): `part1 vectors 420 max rel diff … = 3.128e-14`; `part2 reversal A->-A True permutation changes A in 200 of 200, RV unchanged True scale-invariant True`; `max rel diff = 3.128e-14`; `IDENT OK`

## G3 — тот же путь баров: V6 (`hv2_m10.bar_returns`) и W1-A (`wa_data.bars_table`) берут `daily.main_session` + `daily.intraday_returns`; сверка на синтетических барах `v6_1b_sig.day_table` против своей формулы по `daily.intraday_returns`
CHECK: тот же скрипт, строка `BARS OK`
EXPECT: `BARS OK`, max rel diff ≤ 1e-12 по всем синтетическим дням
EVIDENCE: 23:15:27, rc 0: `part3 synthetic bar days 30 max rel diff … = 6.199e-15`; `BARS OK`

## G4 — прежние результаты канала (V6 A1/A2/A3, DX-A, W4-S2, NSR N2.4) выписаны в DIFF.md из сохранённых таблиц с путями
CHECK: `grep -c "A_INFO.csv\|W4_STAGE1.csv\|DXA\|NSR_AUDIT.md" docs/otchety/harj_struct/W8/V/DIFF.md`
EXPECT: ≥ 4
EVIDENCE: 23:15:27 — `3` (не совпало: DX-A было записано без пути к таблице); в DIFF.md добавлен источник `DXA.csv` (sha256, строки 4 и 20); 23:15:43 — `4` (rc 0)

## G5 — отличие от Y, H, V7, Г3 выписано (формула/канал каждого)
CHECK: `grep -c "^| Y\|^| H\|^| V7\|^| Г3" docs/otchety/harj_struct/W8/V/DIFF.md`
EXPECT: 4
EVIDENCE: 23:15:43 — `4` (rc 0)

## G6 — кода `models_v2/s18/wv_*.py` нет (остановка без кода), запрещённые файлы не тронуты
CHECK: `ls models_v2/s18/ | grep -c "^wv_"`; `git status --short CHECKPOINT.json ALL_TRIALS.csv STATUS.md docs/resheniya/zhurnal.md` и sha256 `docs/otchety/harj_struct/CHECKPOINT.json` до/после
EXPECT: 0; sha256 до = после
EVIDENCE: 23:15:57 — `0`; `cmp sha_before.txt sha_after.txt` → `sha_same` (`docs/otchety/harj_x1/CHECKPOINT.json` 88f05f9c…, `ALL_TRIALS.csv` d59d3932…, `STATUS.md` 5c566e11…, `docs/resheniya/zhurnal.md` c3e0a18d…; путь CHECKPOINT/ALL_TRIALS — `harj_x1`, как `r_reg.CKPT`, в CHECK выше ошибочно `harj_struct`); `data/regen/harj_struct/W8` не создан

## ABANDON (только с причиной; гейт не удалять и не переписывать)

## Реестр
закрыто 6 из 6; ABANDON: 0; pending: 0

# GATES — S-T-SPEC: спецификация пилота N1.6 до счёта (Ж-262, Ж-263), arhitektor, 12.11.2026

Задание: `docs/zadaniya/2026-11-12_nsr_spec_arhitektor.md` (аудит принят дирижёром в 21:52 по `date`). Владение: `docs/otchety/harj_struct/S_T_SPEC.md`, этот файл, `models_v2/s18/t_spec_chk.py` (только чтение).
Файл записан до работы над спецификацией (21:55 по `date`); EVIDENCE — из прогонов 22:00–22:01. Прогнозов, C0, реестра, CHECKPOINT в этом листе нет.
`S` = scratchpad сессии (`git_before2.txt` — снимок `git status` до работы, 21:54).

Часть 1 — гейты спецификации (закрываются этим листом). Часть 2 (разд. 11 `S_T_SPEC.md`) — гейты листов реализации D.G1…O.G2; они закрываются исполнителями листов, здесь только объявлены.

**Проверка проверщика.** `t_spec_chk` прогнан на 6 мутированных копиях спецификации в scratchpad (`$S/mut_spec_chk.py`): убран C0-b, несуществующая функция, подменён sha, 868 → 869, у T-M5 убран гейт, подменено число S-RCD — пойманы 6 из 6 (22:00).

## Часть 1. Гейты спецификации

## GT1 — `S_T_SPEC.md` существует, разделы 1–12
CHECK: grep -c "^## " docs/otchety/harj_struct/S_T_SPEC.md
EXPECT: 12
EVIDENCE: `12` (22:01)

## GT2 — девять пунктов поручения покрыты (формулы и вложение, C0, отличие, PIT, критерии и T-DEC, реестр, листы, мутации, время)
CHECK: python3 -W ignore -m models_v2.s18.t_spec_chk --items
EXPECT: «items 9/9», код 0 (каждый пункт — набор обязательных строк в своём разделе)
EVIDENCE: `items 9/9 missing: []`, rc 0

## GT3 — ссылки на код верны: каждый `models_v2/…py` существует, каждое `модуль.функция` / `модуль.КОНСТАНТА` найдено в файле
CHECK: python3 -W ignore -m models_v2.s18.t_spec_chk --refs
EXPECT: «refs ok N/N», код 0
EVIDENCE: `refs ok 60/60 bad: []`, rc 0 (новые `t_*.py` листов не проверяются — их ещё нет)

## GT4 — таблица входов (sha256[:16]) совпадает с файлами на диске
CHECK: python3 -W ignore -m models_v2.s18.t_spec_chk --sha
EXPECT: «sha ok N/N», код 0
EVIDENCE: `sha ok 20/20 bad: []`, rc 0

## GT5 — предпосылки вложения на сохранённых рядах (без расчёта прогнозов)
CHECK: python3 -W ignore -m models_v2.s18.t_spec_chk --pre
EXPECT: «pre ok», код 0; печать N 863, N_wide 3431
EVIDENCE: `rck: строк 2198, активных месяцев 75; feat: 3124 сессии; база N 863, N_wide 3431; строк T в реестре 0`, `pre ok []`, rc 0 (θ S-RCK постоянен внутри месяца, θ ≡ 0 и active = False до 2020-08-03, ключей S.T.* нет)

## GT6 — числа прежних рядов в спецификации совпадают с исходными таблицами
CHECK: python3 -W ignore -m models_v2.s18.t_spec_chk --nums
EXPECT: «nums ok N/N», код 0
EVIDENCE: `nums ok 12/12 bad: []`, rc 0

## GT7 — обязательные мутации поручения (12) перечислены, у каждой — лист и гейт, который её ловит
CHECK: python3 -W ignore -m models_v2.s18.t_spec_chk --mut
EXPECT: «mutations 12/12 with gate», код 0
EVIDENCE: `mutations 12/12 with gate bad: [] | всего строк T-M: 15`, rc 0

## GT8 — проверка только читает: хэш всех файлов `docs/otchety/harj_struct`, `docs/otchety/harj_x1`, `data/regen/harj_struct` до и после прогона всех режимов `t_spec_chk`
CHECK: python3 -W ignore -m models_v2.s18.t_spec_chk --all
EXPECT: «readonly ok» (хэши до = после), код 0
EVIDENCE: все шесть режимов ok и `readonly ok`, rc 0 (22:01; вывод — `$S/tspec_all.txt`)

## GT9 — записаны только файлы владения
CHECK: git status --porcelain --untracked-files=all > $S/git_after2.txt; diff $S/git_before2.txt $S/git_after2.txt
EXPECT: добавлены только `?? docs/otchety/harj_struct/S_T_SPEC.md`, `?? docs/otchety/harj_struct/GATES_T.md`, `?? models_v2/s18/t_spec_chk.py` (чужие строки других сессий — перечисляются отдельно)
EVIDENCE: diff — ровно 3 добавленные строки: `?? docs/otchety/harj_struct/GATES_T.md`, `?? docs/otchety/harj_struct/S_T_SPEC.md`, `?? models_v2/s18/t_spec_chk.py`; изменённых нет (22:00)

## GT10 — запрещённое не читалось (опционы, RVI, IV, `.env`, `test_locked/`), прогнозы и метрики не считались, целевая RV t⁺ не читалась
CHECK: РУЧНОЙ — чтение не журналируется; список открытых путей в EVIDENCE; `t_spec_chk` читает только колонки d, t_plus, θ из `rck.parquet` и колонки компонент из `feat.parquet` (проверяется ревью кода: `grep -n "read_parquet" models_v2/s18/t_spec_chk.py`)
EXPECT: нет путей с rvi|option|opcion|implied|test_locked|.env; `read_parquet` с явным `columns=` без `rv`
EVIDENCE: РУЧНОЙ. `grep` → строка 115: `pd.read_parquet(RCK, columns=["d", "refit_R", "active"] + THETA)`; `feat.parquet` — только схема и число строк (`pq.ParquetFile`, строки 127, 131). Открывались: задание и блоки `docs/zadaniya/2026-11-12_*`; `S_RCD_SPEC.md`, `GATES_SRCD.md` (начало), `S_R_SPEC.md` (grep), `NSR_AUDIT.md` (grep); код `models_v2/s18/{cm_model,r_loss,r_walk,r_walk_ctx,c_decomp,c_data,c_factor,cm_feat,rd_reg}.py`; `CHECKPOINT.json` (ключи `S.*.registered`, чтение), `ALL_TRIALS.csv` (id), `R/cost.json`; sha256 входов. Ни одного пути с rvi, option, opcion, implied, test_locked, .env. Отклонение от буквы EXPECT: в `t_spec_chk` колонки `t_plus` нет (не нужна), колонки `refit_R`, `active` добавлены — это не RV и не прогноз.

## ABANDON
нет

## Реестр (часть 1)
закрыто 10 из 10 (GT10 — ручной); ABANDON: 0; pending: 0. Часть 2 (гейты листов) — объявлена, не исполнялась.

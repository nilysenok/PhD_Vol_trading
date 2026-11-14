# GATES — лист AC-DX (Ж-271 п. 1–2), kodir, 14.11.2026 (начато 16:09, закрыто 16:13 по date)

Файлы: `models_v2/s18/ac_dx.py`, `ac_dx_tab.py`; выходы `docs/otchety/harj_struct/AC_DX.csv`, `AC_DX_REPS.csv`, `AC_DX.md`. Новый счёт синтетики не запускался. Защищённые файлы до работы: 4499 файлов, sha набора `a41cd9499310f81664c0a2f3caf9577df7526d59c867404d1cd4356d89b8898e` (скрипт scratchpad `ac_dx/protect.py`).

## G1 — агрегаты Y.* воспроизводятся из поповторных строк до 1e-12
CHECK: `python3 -W ignore models_v2/s18/ac_dx.py --check`
EXPECT: в выводе «G1 сверка Y.*: N ключей, max|Δ| ≤ 1e-12», rc 0
EVIDENCE: «G1 сверка Y.*: 361 ключей, max|Δ| ≤ 1e-12», rc 0 (в CSV `G1.max_abs_diff` = 0; охвачены share_e/efr/q/qfr, d_AM_AMT_e, взаимодействие, d_AM_AMP_e, цена на нуле, пороги (а), (а′), (в), admitted, средние и sd по рядам)

## G2 — CSV и REPS записаны, sha входов в шапке
CHECK: `python3 -W ignore models_v2/s18/ac_dx.py --write`, затем `grep -c input_sha256 docs/otchety/harj_struct/AC_DX.csv`
EXPECT: rc 0; три файла существуют; строк input_sha256 ≥ 3
EVIDENCE: `--write: ok`, rc 0; строк input_sha256 = 7 (S_AL_SYN.csv, CHECKPOINT.json, S_AL_SPEC.md, AL_AUDIT.md, S_AL_SYN_VERIFY.md, S_AL_REPORT.md, S_AL_TUNE.csv); у REPS — комментарии `# input_sha256` в шапке; AC_DX.csv sha256 048793c1…a2b9, REPS b79269bc…b4b4, md da0750dd…5d

## G3 — `--check` rc 0, выходы не меняются
CHECK: sha256 AC_DX*.* до и после `--check`
EXPECT: rc 0, хэши равны
EVIDENCE: `--check: ok`, rc 0; sha256 трёх выходов до и после совпали (048793c1…, b79269bc…, da0750dd…)

## G4 — `--check-rule`: известный ответ
CHECK: `python3 -W ignore models_v2/s18/ac_dx.py --check-rule`
EXPECT: rc 0; новая выбирает λ с наименьшей средней валидационной QLIKE, старая — больший λ, мутант argmax — худший
EVIDENCE: rc 0; w = 3 у всех λ (ничья); средняя валидационная QLIKE: λ=0,1 — 0,07088; 0,01 — 0,01941; 0,001 — 0,04082; pick_new = 0,01 (лучший), pick_old = 0,1 (худший), мутант argmax = 0,1; `rule.verdict = подпись`

## G5 — ответ п. 6 по объявленному правилу для каждого сценария и уровня
CHECK: `grep "\.answer," docs/otchety/harj_struct/AC_DX.csv`
EXPECT: 8 строк (4 сценария × F, F_fr)
EVIDENCE: 8 строк: mem F_fr/F — не различимо; int F_fr — не различимо; int F — улучшает оба, уменьшая преимущество; null и weak (F_fr, F) — ухудшает

## G6 — проверка объяснения проверяющего на 64 повторах
CHECK: `grep "expl\." docs/otchety/harj_struct/AC_DX.csv`; строки AC_DX_REPS.csv = 4·64
EXPECT: счётчики n_up/n_down/n_both/n_abs/n_all для S-int; 256 строк данных
EVIDENCE: S-int: до слоёв a(new) > a(old) — 63 из 64; после слоёв a(new) ≤ a(old) — 63; условие 1 (оба) — 62; условие 2 (e(F;new) < e(F;old) у AM и AMT) — 59; оба условия — 57 из 64. REPS: 257 непустых строк без комментариев = заголовок + 256

## G7 — CHECKPOINT, реестр, S_AL_*, data/regen/harj_struct не изменены
CHECK: `python3 .../scratchpad/ac_dx/protect.py` после работы
EXPECT: `4499 a41cd9499310f81664c0a2f3caf9577df7526d59c867404d1cd4356d89b8898e`
EVIDENCE: `4499 a41cd9499310f81664c0a2f3caf9577df7526d59c867404d1cd4356d89b8898e` (после `--write`, `--check`)

## Правка класса № 178 (перепроверка входа)
Что изменилось в числах: ничего; вход CHECKPOINT → ключ S.AL.SYN (класс № 178). В шапке вместо sha всего CHECKPOINT.json — sha ключа `S.AL.SYN` (`json.dumps(..., ensure_ascii=False, sort_keys=True)`).
CHECK: `python3 -W ignore models_v2/s18/ac_dx.py --write`, затем `--check`; `diff` CSV с коммитом `98ddd38e`; `scratchpad/ac_dx/ckcopy.py` (копия CHECKPOINT); `pytest tests/test_s18_ac_dx_*.py`
EXPECT: `--check` rc 0; CSV отличается только строкой входа и `note.changed_in_numbers`; посторонний ключ не ломает, подмена `S.AL.SYN` ловится
EVIDENCE: `--check: ok`, rc 0; diff: изменена строка `input_sha256…CHECKPOINT.json#S.AL.SYN` и добавлена `note.changed_in_numbers`, остальное идентично; копия с ключом `S.ZZ.EXTRA` — rc 0, копия с изменённым `S.AL.SYN` — rc 1 (расхождение во всех трёх выходах); 58 passed. Боевой CHECKPOINT не писался. Набор защищённых файлов теперь 4583, sha `6e2c7e7c…` — его меняют другие этапы (`S.AC.OR`), не AC-DX.

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0

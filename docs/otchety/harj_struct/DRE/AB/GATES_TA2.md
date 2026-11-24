# GATES — Т-А2: тесты `dab_rule.py` и `dab_reg.py` (Ж-308), тестировщик, 24.11.2026 (записано до работы 11:3x; EVIDENCE 11:5x по `date`)

Файлы: `tests/s18_dab_rule_helpers.py`, `tests/test_s18_dab_rule*.py` (rule, label, ctrl, proc, read, chk, load, real), `tests/test_s18_dab_reg*.py` (reg, reg_mut) — каждый ≤ 500 строк (макс. 192). Seeds 49900…49999; колонка rv реальных рядов не читается; запись — только на временной копии корня в scratchpad `ta2/roots/`; боевые CHECKPOINT / ALL_TRIALS / `data/regen/**` — сторож по снимку (`s18_dab_helpers.guard`, автоиспользуется каждым модулем). Код автора не менялся; дефектов, требующих `xfail`, не найдено.

## G1 — ветки копий RG и нейтральная точка (rule)
CHECK: `python3 -W ignore -m pytest tests/test_s18_dab_rule.py -q`
EXPECT: passed; x_of ≡ 0, пустой пул, (0, 0) в части месяцев → F = RG побитно; src = AB ровно на S с ненулевой оценкой; F = независимый `Ref`; мутанты нейтральной точки пойманы
EVIDENCE: 11 passed (4 честных + 7 мутантов: neutral_recompute, zero_not_copy_label, inactive_month_ab, common_norm_after_switch, mask_row_in_S, assemble_no_cover, assemble_no_inactive_guard); причины падения мутантов — по смыслу (скрипт `scratchpad/ta2/reasons.py`)

## G2 — метка RG по RV (rule)
CHECK: `python3 -W ignore -m pytest tests/test_s18_dab_rule_label.py -q`
EXPECT: passed; top = независимая реализация правила по Y; не зависит от (a, b) и вида ряда; мутанты «метка по F», «метка по будущему», «метка по подогнанному F» пойманы
EVIDENCE: 5 passed (2 честных + 3 мутанта)

## G3 — контроли: общий пул, строки S, обнуления, AB-c, оптимальность на независимой цели (rule)
CHECK: `python3 -W ignore -m pytest tests/test_s18_dab_rule_ctrl.py -q`
EXPECT: passed; n_pool, n_inf, active, refit, top, F_A, RG, d, t⁺, rv, W9, DRe общие; AB-a b ≡ 0, AB-b a ≡ 0, AB-c a = b = 0; F = RG·e^c на src = AB ⊆ S; f(оценка) ≤ минимум сетки по `Ref.f`; мутанты контролей пойманы
EVIDENCE: 11 passed (3 честных + 8 мутантов: ctrl_c_on_all_rows, ctrl_a_has_b, ctrl_b_has_a, ctrl_c_has_a, ctrl_other_pool_a, ctrl_other_pool_c, ctrl_j_swapped, ctrl_n_inf_other_for_b)

## G4 — процесс rule: require, run, check, rck, load, CLI
CHECK: `python3 -W ignore -m pytest tests/test_s18_dab_rule_proc.py tests/test_s18_dab_rule_read.py tests/test_s18_dab_rule_chk.py tests/test_s18_dab_rule_load.py -q`
EXPECT: passed; require отказывает без ADMIT admitted = true / ключа / строк, n = 1105 из ключа (не 1101, не число строк, не максимум по ключам); run — отказ до записи, повтор иным содержимым — отказ, `load` не вызван без регистрации; check только читает; d, t⁺, rv = rck; CLI под `__main__`
EVIDENCE: proc 14 passed; read 7 passed; chk 8 passed + 1 skipped (`DAB_SLOW`); load 9 passed. С `DAB_SLOW=1` — chk 9 passed (`dab_rule --check` на реальных состояниях, синтетика W0: rc 0, «OK», боевое дерево равно)

## G5 — процесс reg: dry-run не пишет, отказы до записи, N = 1105 / 3967, id не позицией, REG.json, CLI
CHECK: `python3 -W ignore -m pytest tests/test_s18_dab_reg.py tests/test_s18_dab_reg_mut.py -q`
EXPECT: passed; 20 отказов `--write` с равным деревом; запись на копии — 4 строки по id, остальные ключи побитно, `require` проходит; мутанты reg пойманы
EVIDENCE: reg 3 passed; reg_mut 21 passed (20 мутантов reg + CLI-охрана)

## G6 — сводка: размеры ≤ 500, время ≤ 5 мин, боевые файлы не тронуты
CHECK: `python3 -W ignore -m pytest tests/test_s18_dab_rule*.py tests/test_s18_dab_reg*.py -q -p no:cacheprovider` (и с `DAB_SLOW=1`); `wc -l`; `ls data/regen/harj_struct/DRE`
EXPECT: passed; ≤ 5 мин; AB-каталога выходов нет
EVIDENCE: без `DAB_SLOW`: 89 passed, 3 skipped, 138 с; с `DAB_SLOW=1`: 92 passed, 247 с; строки ≤ 192; `data/regen/harj_struct/DRE` = RG, UE (AB нет); `py_compile` ok; сторож модулей не сработал

## ABANDON
—

## Реестр
закрыто 6 из 6; ABANDON: 0; pending: 0

# GATES — FIX1: доводка перед отказом в `models_v2/s18/dab_core.py` (Ж-308, 24.11.2026)

Решение: `CARD.md` разд. 4 п. 5, строка ↺ «Доводка перед отказом». `$R` = корень проекта, `$S` = scratchpad `.../scratchpad`.

## G1 — воспроизведение отказа перестало быть отказом
CHECK: `DAB_SLOW=1 python3 -W ignore -m pytest tests/test_s18_dab_core_kkt_defect.py -q`
EXPECT: тесты 1–2 XPASS(strict) = «failed» (xfail снимает тестировщик), тест механизма passed
EVIDENCE: 24.11 13:3x — «2 failed, 1 passed»: оба «[XPASS(strict)]» (игрушка; реальный wc 49805, месяц 67), механизм passed

## G2 — где отказа не было, решение побитно прежнее; доводка только при отсутствии прошедших стартов
CHECK: `PYTHONPATH=$R python3 -W ignore $S/fix1/g_same.py`
EXPECT: `same ok` (fit нового кода = fit старой копии побитно на задачах без отказа); `polished` False там
EVIDENCE: «совпало побитно (отказа не было): 575; старый отказывал: 1, из них доведено: 1; расхождения: []; same ok»

## G3 — после доводки условие проверяется тем же `kkt`; невыполнимое — отказ SystemExit как раньше
CHECK: `PYTHONPATH=$R python3 -W ignore $S/fix1/g_refuse.py`
EXPECT: `refuse ok`
EVIDENCE: «отказ: AB fit j, месяц 4 … вызовов kkt: 22» (5 до + 5·(≥1) после доводки), «честная задача: polished True kkt kink», «refuse ok»

## G4 — гейты автора ядра K-А1
CHECK: `PYTHONPATH=$R python3 -W ignore $S/ka1/gN_*.py`, N = 1…9
EXPECT: `gN ok` для всех
EVIDENCE: g1 ok … g9 ok (все девять)

## G5 — тесты ядра, правила, регистрации
CHECK: `python3 -W ignore -m pytest tests/test_s18_dab_core*.py tests/test_s18_dab_rule*.py tests/test_s18_dab_reg*.py -q`
EXPECT: только воспроизведение toy «failed» по XPASS strict (реальный — под DAB_SLOW), остальное passed
EVIDENCE: «1 failed, 221 passed, 6 skipped» — failed = `test_fit_j_refuses_on_kink_in_a_toy` XPASS(strict). Первый прогон показал, что вторая копия строки `ok = [q for q in runs if q["kkt"][0]]` ломала якорь мутанта `ok_starts_not_filtered`; код переписан (один круг с доводкой), якорь снова единственный

## G6 — `--pre`
CHECK: `PYTHONPATH=$R python3 -W ignore -m models_v2.s18.dab_syn_chk --pre`
EXPECT: ok, `fix` зелёный
EVIDENCE: «pre: ok; 161 с»

## G7 — `REG.json`: card_sha256 = sha256(CARD.md), остальное без изменений
CHECK: `shasum -a 256 docs/otchety/harj_struct/DRE/AB/CARD.md`; `git diff --stat docs/otchety/harj_struct/DRE/AB/REG.json`
EXPECT: совпадает, одна строка изменена
EVIDENCE: ba6ff8cf…19dcc1198523417a499f27419edc; `--pre`: «card_sha256 = sha CARD.md: True; load_reg ok»

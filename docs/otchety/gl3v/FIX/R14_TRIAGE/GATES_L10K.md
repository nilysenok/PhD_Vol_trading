# GATES_L10K — лист Л10-К (замечание Л9-П: строка «GJR к HAR-J» слайда 7)

Код: `models_v2/gl3v/pres/simple.py` (`problems_gjr(text, src)`; своя `_has_simple_own`), `pres/s_res.py` (`_gjr_vs_harj` выбирает строку 3.5 по `tab3.simple.manifest_has(h)`, не по литералу `SIMPLE_H`).

## G1 — мутанты m13, m15, m17 (копии в `/Users/nilysenok/.claude/jobs/1f358ca9/tmp/l10k/<m>/`)
CHECK: `--check` → `--write` → `--check` в копии, rc сразу после команды.
EXPECT: rc ≠ 0 на всех шагах.
EVIDENCE:
- m13 (`vers_label`: `if True`): check 1, write 1 (отказ), check 1 — «слайд 7: (144): GJR к HAR-J h22: подпись версии должна быть «точная версия HAR-J (простой версии нет)»».
- m15 (`_gjr_vs_harj`: число из строки «HAR-J», точная): check 1, write 1, check 1 — «(142): GJR к HAR-J h1: +38 ≠ +37 (T2019: GJR 0.4149 к HAR-J 0.3025, простая версия HAR-J); … h5: +83 ≠ +80».
- m17 (`vers_label` → «HAR-J»): check 1, write 1, check 1 — «подпись версии должна быть «простая версия HAR-J»» (h1, h5), «точная …» (h22).
Закрыт.

## G2 — пять `--check`
EVIDENCE: tab3, svod.build, pres.build, otd.build, otd.otchet — rc 0 каждый. Материалы не пересобирались (числа слайда 7 те же: +37 / +80 / +94), `git status` — без производных.
Закрыт.

## G3 — `pytest -q -p no:cacheprovider tests/test_gl3v_pres*.py tests/test_gl3v_r14*.py`
EVIDENCE: 177 passed, 0 failed.
Закрыт.

## G4 — `git status --porcelain --untracked-files=no`
EVIDENCE: изменены `models_v2/gl3v/pres/simple.py`, `pres/s_res.py` (владение); `docs/zadaniya/2026-12-03_gl3v_l8_142_fix2.md` изменён до меня (файл задания).
Закрыт.

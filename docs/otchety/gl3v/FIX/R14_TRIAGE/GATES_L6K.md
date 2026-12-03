# GATES_L6K — лист Л6, кодер (03.12.2026)

G1. CHECK: `grep -rc "HAR-J (рекомендованная)" docs/otchety/gl3v/{TAB,SVOD,PRES} docs/otchety/gl3v/OTCHET_R14.md | grep -v ":0"`
EXPECT: пусто. EVIDENCE: пусто.

G2. CHECK: `grep -c "HAR-J (простая)" PRES/SLAJD_7.md PRES/SLAJD_25.md`
EXPECT: > 0 в обоих. EVIDENCE: SLAJD_7 — 7, SLAJD_25 — 3.

G3. CHECK: `python3 -W ignore -m models_v2.gl3v.{tab3,svod.build,pres.build,otd.build,otd.otchet} --check`
EXPECT: rc 0. EVIDENCE: все пять rc 0 (после полной пересборки `--write` в том же порядке).

G4. CHECK: scratchpad `l6k/mut_g4.py` (подмена `SIMPLE_H = ()` в `s_res`, `s_oth`; `build.render_all`).
EXPECT: BuildError. EVIDENCE: «слайд 7: (142): строк «HAR-J (простая)» 3, нужно не меньше 5»; честный путь — 11 слайдов.

G5. CHECK: `git status --porcelain --untracked-files=no`
EXPECT: только владение. EVIDENCE: изменённые файлы — `pres/{build,s_oth,s_res}.py`, `tab3/{spec,blocks,tabs_full}.py`, производные TAB/SVOD/PRES/OTD/OTCHET_R14 (OTD — генераторы `otd.*`, обязательны к пересборке), `tests/test_gl3v_r14b_hjx.py` (тестировщик). GL2/CH2_SOURCES.csv перезаписан `GL2/scripts/build.py` и возвращён вручную (см. отчёт).

G6. CHECK: `pytest -q -p no:cacheprovider tests/test_gl3v_pres*.py tests/test_gl3v_tab3*.py tests/test_gl3v_svod*.py tests/test_gl3v_r14d_harj.py`
EXPECT: красные названы. EVIDENCE: 1 failed — `test_gl3v_pres_r5_labels.py::test_slide25_both_qlike_rows_carry_keys_caveat` (`len(rows) == 2`; теперь три строки QLIKE: точная, простая, гибрид — раскладка (142)); правит тестировщик.

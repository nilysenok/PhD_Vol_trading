# GATES — лист Л8, раздел К (кодер), 03.12.2026

G1 CHECK: копия `models_v2` в `/Users/nilysenok/.claude/jobs/1f358ca9/tmp/l8k_g1/` (docs, data — символические ссылки), мутант (в2): в `pres/s_res.py` простая в графике слайда 7 на h22 (`if True`); `PYTHONPATH=<копия> python3 -W ignore -m models_v2.gl3v.pres.build --check`
EXPECT: rc ≠ 0
EVIDENCE: rc 1; «КРАСНОЕ: сборка отказала: слайд 7: (142): строка «HAR-J (простая)» — число на h1 и h5, прочерк на h22; получено ['—', '0,3025', '—', '0,4266', '—', '0,4235']»; `--write` мутанта — rc 1 («отказ: слайд 7 …»), файлы не записаны.

G2 CHECK: `awk '/простая/ && /\|/' docs/otchety/gl3v/TAB/TAB_ITOG_BLOCKS.md`
EXPECT: на h22 числа нет
EVIDENCE: строки «HAR-J (простая) | 0,3714 (0,3703) | 0,6357 (0,6324) | — |» и ещё четыре (В3, В4–В6 …): третья колонка (h22) — «—» везде; по годам h22 — колонки простой нет.

G3 CHECK: `python3 -W ignore -m models_v2.gl3v.{tab3,svod.build,pres.build,otd.build,otd.otchet} --check`
EXPECT: rc 0
EVIDENCE: tab3 rc=0, svod.build rc=0, pres.build rc=0, otd.build rc=0, otd.otchet rc=0.

G4 CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_pres*.py tests/test_gl3v_tab3*.py tests/test_gl3v_svod*.py tests/test_gl3v_r14*.py`
EXPECT: красные названы поимённо с причиной
EVIDENCE: 1 failed, 243 passed, 2 skipped (354 с). Красный: `tests/test_gl3v_pres_r5_labels.py::test_slide25_mutant_simple_row_lost_is_caught` — тест ждёт `AssertionError` от собственной проверки, а мутант (простая потеряна на слайде 25) теперь отказывает раньше: `BuildError` из `need_simple`. Сила не потеряна (мутант ловится строже), нужно `pytest.raises((AssertionError, BuildError))`; тест — владение Т4.

G5 CHECK: `git status --porcelain --untracked-files=no`
EXPECT: только файлы владения
EVIDENCE: изменены `pres/build.py`, `pres/s_res.py`, `tab3/blocks.py`, `tab3/render.py`, `tab3/spec.py`, производные TAB_ITOG_3.8.md, TAB_ITOG_BLOCKS.md, SLAJD_7.md, PRES_SNAPSHOT.json, SVOD.md, OTD_{T1,HARJ,HYB}.md, OTCHET_R14.md; чужие: тесты Т3; `docs/plany/lg5_tochnaya/VOSSTANOVLENIE.md` изменён не мной (не генераторы листа) — не трогал.

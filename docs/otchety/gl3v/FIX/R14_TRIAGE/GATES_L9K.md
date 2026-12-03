# GATES — лист Л9, раздел К (кодер), 03.12.2026

G1 CHECK: `awk -F, '$1=="3.5" && $2=="HAR-J (простая)" {print $2","$3}' docs/otchety/gl3v/TAB/TAB_ITOG_3.5.csv`
EXPECT: только H = 1 и H = 5
EVIDENCE: rc=0, вывод `HAR-J (простая),H = 1` и `HAR-J (простая),H = 5`; строки h22 нет (было: 0,4235 с подписью UPR8.HJ22.N1).

G2 CHECK: копии `/Users/nilysenok/.claude/jobs/1f358ca9/tmp/l9k/<m>` (`PYTHONPATH=<копия> python3 -W ignore -m models_v2.gl3v.<модуль> --check`, затем `--write`, затем снова `--check`; `docs`/`data` — символические ссылки, `--write` мутанта отказывает до записи)
EXPECT: rc ≠ 0 с сообщением; после `--write` мутантом остаётся rc ≠ 0; боевые файлы не изменены
EVIDENCE:
- мутант 8 (m8, BLOCKS В4–В6: число точной под подписью простой на h1, h5; `tab3`): check rc=1 («… В5 h1: число простой 56,274 ≠ ряд роли simple манифеста 56,202; … В6 h5: … 4,687 ≠ … 4,716»), write rc=1, check после write rc=1.
- мутант 9 (m9, таблица 3.6 слайда 7: число точной под простой; `pres.build`): check rc=1 («слайд 7: таблица М17 h1: 0,3747 ≠ 0,3714; … h5: 0,6360 ≠ 0,6357»), write rc=1, check после write rc=1.
- мутант 9b (m9b, график слайда 7: точная под простой): rc=1 («график h1: 0,2921 ≠ 0,3025 (T2019, рекомендованная); …»), write rc=1, повторный check rc=1.
- мутант 9c (m9c, таблица статуса слайда 7: точная под простой): rc=1 («статус h1: ['0,3737', …] ≠ ['0,3703', …]»), write rc=1, check rc=1.
- мутант «простая на h22 в 3.5» (m3, `has = True` в `tabs.t35`; `tab3`): rc=1 («R14: 3.5 h=22: строка простой HAR-J там, где в манифесте нет роли simple»), write rc=1, check rc=1.
- после всех мутантов `git status --porcelain --untracked-files=no` (без `docs/plany`) — md5 списка не изменился.

G3 CHECK: `python3 -W ignore -m models_v2.gl3v.{tab3,svod.build,pres.build,otd.build,otd.otchet} --check`
EXPECT: rc 0
EVIDENCE: tab3 rc=0, svod.build rc=0, pres.build rc=0, otd.build rc=0, otd.otchet rc=0 (после `--write` в порядке tab3 → pres → otd.build → otd.otchet → svod). PIN `GL2/scripts/lib.py` не краснел.

G4 CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_r14*.py tests/test_gl3v_r13k_harj.py tests/test_gl3v_r13_otd.py tests/test_gl3v_svod*.py tests/test_gl3v_tab3*.py tests/test_gl3v_pres*.py -W ignore`
EXPECT: красные названы поимённо с причиной
EVIDENCE: 1 failed, 271 passed, 2 skipped (382 с). Красный: `tests/test_gl3v_r14b_hjx.py::test_t35_harj_row_is_exact_and_simple_is_separate` — тест ищет строку «HAR-J (простая)» в 3.5 на h22 (`next(...)` → StopIteration) и берёт `inp.t2019("HAR-J", 22, ("rec","both"))` для простой; закрепляет прежнюю раскладку (замечание 1 Л9). Остальное зелёное, включая `r14f_l8` и `pres_r5_labels`.

G5 CHECK: `git status --porcelain` (без `docs/plany`)
EXPECT: только владение
EVIDENCE: код — `tab3/{blocks,chk,tabs}.py`, `tab3/simple.py` (новый), `pres/{build,s_res}.py`, `pres/simple.py` (новый); производные — `TAB_ITOG_3.5.{csv,md}`, `PRES/PRES_SNAPSHOT.json`, `SVOD/SVOD.md`, `OTD/OTD_{T1,HARJ,HYB}.md`, `OTCHET_R14.md`; гейты — `GATES_L8K2.md`, `GATES_L9K.md`.

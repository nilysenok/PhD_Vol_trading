# GATES — лист Л8, раздел К2 (кодер), записано листом Л9-К 03.12.2026

Примечание: код К2 (`blocks.harj_problems` определяет наличие простой по роли simple манифеста `FIX_h*.json`, не через `has_simple`) уже был в HEAD `226ec7850` (функция `_manifest_has_simple`); листом Л9 она перенесена в `tab3/simple.py::manifest_has` без изменения смысла. Гейты ниже выполнены заново на коде Л9, вывод фактический.

G1 CHECK: копии `/Users/nilysenok/.claude/jobs/1f358ca9/tmp/l9k/ht` (`has_simple` → `return True`) и `.../hf` (`return False`); `PYTHONPATH=<копия> python3 -W ignore -m models_v2.gl3v.tab3 --check`
EXPECT: rc ≠ 0, сообщение `harj_problems`
EVIDENCE: ht rc=1, hf rc=1; оба: «(142): В2: в строке «HAR-J (простая)» число там, где простой версии нет, или прочерк там, где она есть (на h22 — прочерк); В3: … В4 … В5 … В6 …».

G2 CHECK: `python3 -W ignore -m models_v2.gl3v.{tab3,svod.build,pres.build,otd.build,otd.otchet} --check`; `git status --porcelain --untracked-files=no`
EXPECT: rc 0; `TAB_ITOG_BLOCKS.md` не изменён правкой К2
EVIDENCE: tab3 rc=0, svod.build rc=0, pres.build rc=0, otd.build rc=0, otd.otchet rc=0 (после пересборки Л9); `TAB_ITOG_BLOCKS.md` в `git status` не значится (изменены 3.5.csv/.md и их производные — по замечанию 1 Л9, не по К2).

G3 CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_tab3*.py tests/test_gl3v_r14*.py` (входит в широкий набор Л9, G4 `GATES_L9K.md`)
EXPECT: 0 failed
EVIDENCE: 1 failed — `tests/test_gl3v_r14b_hjx.py::test_t35_harj_row_is_exact_and_simple_is_separate` (ждёт строку простой в 3.5 на h22: прежняя раскладка, замечание 1 Л9; тест не мой — правит тестировщик Л9-Т). Остальные в этих файлах зелёные.

G4 CHECK: `git status --porcelain --untracked-files=no`
EXPECT: изменён только `blocks.py` (по К2)
EVIDENCE: по К2 одному — `tab3/blocks.py` (импорт `simple`, замена `_manifest_has_simple`); прочие изменения — Л9 (см. `GATES_L9K.md`). Закрыто частично по формулировке («только blocks.py»): совместно с Л9 изменены ещё файлы Л9.

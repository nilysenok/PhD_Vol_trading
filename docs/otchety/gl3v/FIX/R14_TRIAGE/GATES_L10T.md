# GATES Л10-Т (тестировщик, 03.12.2026)

Владение: `tests/test_gl3v_r14f_l8.py` (дописан блок «Л10-Т»), этот файл. Код не менялся.

## G1 — оракул строки «GJR к HAR-J» (подпись по роли simple в `FIX_h*.json`, процент по `T2019.csv`, свой разбор, без `pres/simple.py`)
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_r14f_l8.py -k "gjr"`
EXPECT: passed; значения +37 / +80 / +94; подписи простая, простая, точная
EVIDENCE: 32 passed по файлу целиком (в нём gjr-тесты); честная сборка и записанный `SLAJD_7.md` проходят

## G2 — мутанты m13, m17, m15 (monkeypatch на `s_res`, без утечки)
CHECK: `-k "mutants_gjr"`
EXPECT: оракул теста находит расхождение, и `build.render_all` даёт BuildError «слайд 7»
EVIDENCE: m13 (`vers_label` → «простая» на h22), m17 («HAR-J»), m15 (`manifest_has` → False, число из точной строки) — все три ловятся; `test_gjr_mutants_do_not_leak` passed

## G3 — `SIMPLE_H` равен горизонтам с ролью simple в манифесте
CHECK: `-k "simple_h"`
EXPECT: литералы `s_res`, `s_oth`, `simple` == (1, 5); мутанты (1, 5, 22) и (1,) в каждом из трёх модулей падают
EVIDENCE: passed (6 мутантов)

## G4 — широкий набор
CHECK: `pytest -q -p no:cacheprovider tests/test_gl3v_r14*.py tests/test_gl3v_r13k_harj.py tests/test_gl3v_r13_otd.py tests/test_gl3v_svod*.py tests/test_gl3v_tab3*.py tests/test_gl3v_pres*.py`
EXPECT: 0 failed
EVIDENCE: 297 passed, 2 skipped, 0 failed

Замечание: проверка `SIMPLE_H` — по значению литерала; поведенческая связь (раскладка при подмене литерала) самой сборкой не ловится — кроме слайда 7 (график) через `problems7`. Закрыто 4 из 4.

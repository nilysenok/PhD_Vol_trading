# GATES_L6T — тестировщик листа Л6 (142), 03.12.2026

G1. CHECK: `python3 -W ignore -m pytest -q -p no:cacheprovider tests/test_gl3v_r14b_hjx.py tests/test_gl3v_r14e_status142.py`
EXPECT: 0 failed. EVIDENCE: `11 passed in 8.25s`.

G2. Таблица «прежняя проверка → новая» — в ответе тестировщика (отчёт).
EVIDENCE: дана.

G3. Мутанты (встроены в тесты, подмена исходника боевой функции или monkeypatch):
- основная строка 3.8 — простая → `test_t38_has_exact_rows_and_mutation_is_caught` (сообщение «не точная версия»).
- строка простая потеряна → тот же тест («нет отдельной строки простой»).
- статус по точной → `test_mutation_cell_status_by_exact_is_caught` (tab3/cell.py, подмена исходника `rows`) и `test_mutation_svod_status_by_exact_is_caught` (`svod/cur._yes`).
EVIDENCE: все четыре теста в G1 зелёные; в мутанте cell guard `assert old in src`, поэтому слепой подмены нет.

G4. CHECK: `git status --porcelain --untracked-files=all | grep -E "r14b_hjx|r14e"`
EXPECT: только мои тесты. EVIDENCE: ` M tests/test_gl3v_r14b_hjx.py`, `?? tests/test_gl3v_r14e_status142.py`.

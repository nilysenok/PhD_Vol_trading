# GATES L8-T4 (тестировщик после кодера), 03.12.2026

| Гейт | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|
| G1 | `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_pres*.py tests/test_gl3v_tab3*.py tests/test_gl3v_svod*.py tests/test_gl3v_r14*.py` | 0 failed | 255 passed, 2 skipped, 0 failed (358 с) |
| G2 | мутанты (monkeypatch) → упавшая проверка | падают | см. ниже |
| G3 | `git status --porcelain --untracked-files=no` | только файлы владения | мои: `tests/test_gl3v_pres_r5_labels.py`, новый `tests/test_gl3v_r14f_l8.py`, этот файл; `docs/plany/ustojchivost_HJ22/*`, `tolkovaniya.md` изменены не мной |

Мутанты (все исполнены, тест ловит):
- слайд 25: простая потеряна → `BuildError` «слайд 25: (142): строка «HAR-J (простая)» — число на h1 и h5…» (`test_slide25_mutant_simple_row_lost_is_caught`, теперь с `match`); правило сборки снято → `AssertionError` своей проверки (`…_by_own_check_without_build_rule`).
- слайд 7, график: число точной на h22 под подписью простой → `BuildError` (`test_mutant_slide7_exact_value_under_simple_label_on_h22_is_caught`); простая потеряна на h1 (`…_dash_on_h1_…`).
- BLOCKS: `has_simple` ≡ True / ≡ False → независимый оракул (series_id манифеста) находит 5 из 5 строк (`test_mutant_blocks_*`).

Таблица «до → после»: `test_slide25_mutant_simple_row_lost_is_caught` — было: любой `AssertionError` (падал `BuildError`); стало: `BuildError` с текстом причины + отдельный тест прежнего уровня при снятом правиле сборки (сила не потеряна).

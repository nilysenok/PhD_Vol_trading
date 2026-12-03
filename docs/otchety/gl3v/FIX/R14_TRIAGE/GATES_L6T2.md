# GATES Л6-Т2 (тестировщик, 03.12.2026)

Владение: `tests/test_gl3v_pres_r5_labels.py`. Код не менялся.

## G1
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_pres*.py`
EXPECT: 0 failed
EVIDENCE: 94 passed in 7.98s

## G2 прежняя проверка -> новая
| прежняя | новая |
|---|---|
| `len(rows) == 2` | подписи строк QLIKE == ["HAR-J (точная)", spec.HJS, "Гибрид"] (имя простой — из `tab3.spec.HJS`) |
| оговорка (CAVEAT, n = 39236, «слайдов 3, 5, 13, 14, 16») в каждой строке | то же, в каждой из трёх, включая простую |
| RMSE/MAE без оговорки | то же; плюс простая есть в строках RMSE и MAE (2 шт.) |
| — | простая: итог h1, h5 числом, h22 — прочерки |

## G3 мутанты
- «строка простая потеряна» (`s_oth.SIMPLE_H = ()`): `test_slide25_mutant_simple_row_lost_is_caught` — ловится (AssertionError основного теста).
- «оговорка потеряна в строке простой» (обёртка `_metric_rows`): `test_slide25_mutant_caveat_lost_in_simple_row_is_caught` — ловится.
- прежний мутант `keys_note -> ""` сохранён: `test_slide25_mutant_caveat_removed_is_caught` — проходит.
Подмены через `monkeypatch`, утечки нет.

## G4
`git status --porcelain --untracked-files=no`: из моих — только `tests/test_gl3v_pres_r5_labels.py` (плюс `GATES_L6T2.md`, новый).

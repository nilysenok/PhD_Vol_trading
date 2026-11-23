# UE, задание Т-А (тестировщик) — гейты для `due_rule.py`, `due_reg.py`

Записано до тестов 23.11.2026 15:2x MSK по `date`; EVIDENCE — 15:30. Формат `"v": "due-gates-ta-1"`. Seeds тестов — 49400…49499 (SEEDS.md). Команды — из корня репозитория.
`$P` = `python3 -W ignore -m pytest -q -p no:cacheprovider`. Мутанты — копии модулей в scratchpad `ut_a/` (`tests/s18_due_helpers.py::mutant`), основное дерево не правится. Боевые CHECKPOINT, ALL_TRIALS, rck, выходы UE, ADMIT/FREEZE/UE_SERIES не пишутся (сторож в каждом модуле — сверка sha до и после, № 204 г); REG.json пишет другой кодер и не охраняется. Реальная RV для расчётов UE не используется; реальные файлы — только чтение (sha, длина, рамка по меткам и пулам, без x и β̂).

| гейт | что | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | известный ответ x (независимый чистый python: пара по равенству t⁺ = d, max, ln) на 3 мирах (≥ 300 дат) + руками 9 дат | `$P tests/test_s18_due_rule.py -k xd` | passed | 2 passed |
| G2 | известный ответ z (m, s ddof 1, cap, нет центрирования и нижней обрезки; диапазон пула; s = 0), 6 случайных | `$P tests/test_s18_due_rule.py -k zx` | passed | входит в строку G7 (4 passed) |
| G3 | KKT β̂, ĉ своей производной и бисекцией; β̂ = max(0, ·); λ_L = 0,25 аналитически | `$P tests/test_s18_due_rule.py -k "kkt or fit"` | passed | 2 passed |
| G4 | `build` = независимый путь выпуска (помесячно, пул t⁺ ≤ D, ≥ 630, бисекция) на мирах β0 = 0,4 / −0,4 / x ≡ 0; граница пула 629 / 630 | `$P tests/test_s18_due_rule.py -k build` | passed | 2 passed |
| G5 | вложения: β̂ = 0, x ≡ 0, пустой пул, ĉ = 0, естественный β̂ = 0 → побитно RG, src «RG»; UE-k = min(UE-x, max(W9, DRe)); UE-c без x → RG | `$P tests/test_s18_due_rule.py -k "nest or invariants"` | passed | 2 passed |
| G6 | PIT: порча будущего не меняет прошлое; порча RV_d* меняет x строки d*; пул с t⁺ > D и «закрыто + 1» — отказ | `$P tests/test_s18_due_rule.py -k pit` | passed | 1 passed |
| G7 | `series_bad` ловит 8 порч рядов + колонки + пропуск ряда; `real_bad`; структура (импорты, `__main__`, размер, rc 2) | `$P tests/test_s18_due_rule.py -k "series_bad or real_bad or structure or zx"` | passed | 4 passed |
| G8 | реальные входы: sha, длина 2198, рамка 75 месяцев / 1548 / 2 строки без пары (только чтение, без UE) | `$P tests/test_s18_due_rule_real.py` | passed | 5 passed |
| G9 | процесс `due_rule`: require до чтения, run — отказ до записи, повтор, `check` только читает, CLI | `$P tests/test_s18_due_rule_run.py` | passed | 7 passed |
| G10 | мутанты due_rule «вход», «оценка», «ряд» (разд. 9): 34 | `$P tests/test_s18_due_rule_mut.py` | passed | 42 passed (8 честных сценариев + 34 мутанта) |
| G11 | мутанты due_rule «процесс»: 18 | `$P tests/test_s18_due_rule_run_mut.py` | passed | 24 passed (6 + 18) |
| G12 | due_reg: отказы до записи (19 вариантов), дописывание, ключи побитно, N = 1101 / 3959 константы, dry-run, стык с боевым REG.json | `$P tests/test_s18_due_reg.py` | passed | 6 passed |
| G13 | мутанты due_reg (№ 103, 178, 164, 174, 123, 187, N из ключа RG 1098): 31 | `$P tests/test_s18_due_reg_mut.py` | passed | 35 passed (4 + 31) |
| G14 | боевые артефакты не изменены тестами | сторож модулей (sha до / после) + `git status --short docs/otchety/harj_x1 data/regen/harj_struct/DRE/UE` | тесты зелёные; выходов UE нет | все 132 теста зелёные (`$P` всех семи файлов: 132 passed in 45.77s); каталог выходов UE не создан |

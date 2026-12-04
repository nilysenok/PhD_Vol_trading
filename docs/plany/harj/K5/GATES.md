# Гейты круга 5 (HAR-J по тикерам, корневая форма, окно 5, 6, 7 лет)

Время — по `date` Мака, 04.12.2026. Закрыто 9 из 9; ABANDON нет. Команды запускались из корня копии `PhD_Vol_trading_gl3v_harj` с `OMP_NUM_THREADS=2`.

| № | Гейт | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | 36 пар `K5.*` зарегистрированы до счёта | `python3 -m pytest tests/test_gl3v_harj_k5_real.py -q` (тест регистрации раньше любого ряда) | passed | 6 passed; `REG_BEFORE.json`: reg 0 → в реестре 36 reg, 36 res |
| G2 | dev всех, `DEV.csv` с sha256 до full | `sha256` из `DEV.sha256` = хэш `DEV.csv`; mtime DEV.csv ≤ первый ряд full | совпало | `a62debd52b6c51e39ddc038416105cb0d0d88274ba0ba0e9aedd169cb221ac1e` (тест real) |
| G3 | контроль: окно 4 года воспроизводит ряды K4.k5-W4, k1-W4, k5-N-W4, k1-N-W4 до 1e-9 (dev и full) | `KONTROL.json`, `KONTROL_FULL.json` | все ok, ≤ 1e-9 | 12 + 12 сравнений, ok, наибольшее расхождение 0 |
| G4 | full всех 36 пар | `FULL.csv`: строк «круг 5» с М17 full | 36 | 36; накопленно 111 + 36 = 147 |
| G5 | выбор по разделу 4 карточки по 28 клеткам | независимый пересчёт A и R (тест real) | A и выбранная совпали с таблицей | A = 6 клеток, выбрана K5.k1-N-W6; passed |
| G6 | выходы равны пересчёту, `--check` зелёный и не пишет | `python3 -m models_v2.gl3v.harj_k5.k5_komanda --check` | `ok` | «HARJ K5: регистрация, ряды, выбор и таблицы совпадают с пересборкой: ok» |
| G7 | тесты раздела 5 карточки, каждый файл ≤ 50 с | `pytest tests/test_gl3v_harj_k5_{dvizhok,vybor,poryadok,vyhody,potok,check,real}.py` | passed, ≤ 50 с | 24, 13, 7, 6, 4, 4, 6 passed; 6–39 с на файл |
| G8 | запреты соблюдены | `git status`: правки только в `harj_k5/`, `tests/test_gl3v_harj_k5_*`, `docs/plany/harj/K5/`, `data/regen/gl3v/HARJ/K5/`, реестр (72 строки добавлены, 0 удалены) | да | `git diff --numstat REESTR.csv`: 72 0; 2026, `data/fwd*`, `OTL`, `test_locked/`, `.env` не открывались |
| G9 | карточки и чужие пакеты не правились | `git status --short` вне путей выше | пусто | не тронуты `harj_k3`, `harj_k4`, карточки |

Не твои красные: хук остановки может гонять чужие тесты за пределом таймаута; своих красных нет.

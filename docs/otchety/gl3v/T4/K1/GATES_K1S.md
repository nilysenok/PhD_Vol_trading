# GATES_K1S — лист Р8d-K1S (кодер): строгая замена K1 (K1s), семейства значимости, регистрация пар CAL

↺ Файл гейтов записан после первых модулей (`events`, `calc`, `reg`), до регистрации K1s и до счёта: порядок «гейты до кода» нарушен, раскрыто в отчёте. Рабочая копия — `PhD_Vol_trading_gl3v`, ветка `gl3-v`. Команды — из корня копии, `OMP_NUM_THREADS=2`. EVIDENCE — прогон 01.12 03:4x (время по `date`).

| id | Результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | Дата утверждения: известный ответ на синтетике и реальном dev (118 / 99 / 0 строк), мутант «рекомендация вместо утверждения» ловится на реальном h5 и h22 | `python3 -W ignore -m pytest -q tests/test_gl3v_t4k1s_events.py` | passed | 10 passed |
| G2 | Регистрация 30 пар K1s до счёта, отказы до записи, N по своим строкам, префиксы K1 и K1s не смешиваются | `python3 -W ignore -m pytest -q tests/test_gl3v_t4k1s_reg.py tests/test_gl3v_t4k1_reg.py` | passed | 15 passed (K1s) + старый K1 в группе G7 |
| G3 | Ряды K1s: вложение, контроли, h22 «не исполняется» (0 строк), h5 — 99 < 100, пересчёт рядов из входов | `python3 -W ignore -m pytest -q tests/test_gl3v_t4k1s_run.py` и `python3 -W ignore -m models_v2.gl3v.t4k1s.chk --check` | passed; «ряды и реестр совпадают с пересчётом» | 12 passed; chk rc 0 |
| G4 | Семейства A, B, C (+ справочные M, D) с Холмом по m = 3; мутант B с моделью без K1 ловится | `python3 -W ignore -m pytest -q tests/test_gl3v_t4k1s_fam.py` | passed | 10 passed |
| G5 | Отчёты `K1S_DEV.md`, `K1S_FULL.md`, `K1_ZAMENA.md` совпадают с пересборкой; `--check` не пишет | `python3 -W ignore -m models_v2.gl3v.t4k1s.rep --check` и `pytest -q tests/test_gl3v_t4k1s_rep.py` | rc 0; passed | «отчёты совпадают с пересборкой», rc 0; 12 passed |
| G6 | Регистрация CAL: 306 пар, отказы, `--check` не пишет | `python3 -W ignore -m pytest -q tests/test_gl3v_t4cal_reg.py` и `python3 -W ignore -m models_v2.gl3v.t4cal.reg --check` | passed; «сверка ок» | 15 passed; «сверка ок»; в реестре 306 строк `T4CAL*`, повтор `--write` отказан (`RegistryError`) |
| G7 | Закрытый K1 не сломан правкой префикса | `python3 -W ignore -m pytest -q tests/test_gl3v_t4k1_{events,layer,mut,reg,rep,run}.py` и `python3 -W ignore -m models_v2.gl3v.t4k1.rep --check` | passed; rc 0 | 45 passed; «K1: отчёты совпадают с пересборкой» |
| G8 | Регистрация K1s раньше рядов | время регистрации в реестре < mtime рядов `T4K1SH*` | да | регистрация 03:37:38, ряды 03:37:44 |
| G9 | Прежние отчёты и ряды K1 не перезаписаны | `git status --short docs/otchety/gl3v/T4/K1` | только новые файлы (`??`), `K1_DEV.md`, `K1_FULL.md` без `M` | да |

Реестр: закрыто 9 из 9; ABANDON нет. Отступления: порядок гейтов (выше); дата утверждения — граница по закону, не дата собрания (`K1S_CARD.md` разд. 2); `io.check_dev` не используется (баг копии, исправленная проверка — `chk.py`, `chk.py` docstring).

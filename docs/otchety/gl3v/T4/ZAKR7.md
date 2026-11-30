# ZAKR7: красные закрытые циклы гибрида после FIX R7 (коммит `4ff399fd`)

Воспроизведено: `pytest -q -rf tests/test_gl3v_t4c4_*.py tests/test_gl3v_t4c5_*.py` -> 19 failed.

| Тест (число) | Причина (цитата) | Класс | Правка | Тест до правки |
|---|---|---|---|---|
| `t4c4_reg` ×4, `t4c5_reg` ×8, `t4c5_run` ×4 (16) | `VersionMismatch: h5 X: объявлено T2U.Kv.r2, наиболее точная по М17 dev — T2S2.D1`: `reg`/`run` C4 и C5 вызывают `chan.check_versions` и `chan.fix_path` на живом `FIX_h<h>.json` | (в) | `t4c4/fixarch.py` (вход вместо `chan` в `reg`/`run` C4, C5): побайтная копия FIX выпуска `f9c22c68` в `t4c4/fix_f9c22c68/` (имя `FIX_h<h>.json` — `params_sha` хэширует `имя:sha`), порядок файлов в `params_sha` как при регистрации (`sort_key`). Выпуск определён перебором: sha C4 (52+4 пары) и C5 (40 пар) из `REESTR.csv` воспроизводятся только с `f9c22c68` | `tests/test_gl3v_zakr7_fixarch.py`: `params_sha`/`code_sha` равны реестру, ворота на боевом реестре, мутант «живой FIX» (до правки живой FIX даёт иной `params_sha`) |
| `t4c4_chan` ×3: `real_fix_declared_channels_..[5]`, `[22]`, `h5_lightgbm_is_us_l4_not_u5_by_dev` | тест читает живой FIX (`CH.fix_of`): `объявлено T2U.Kv.r2 ... T2S2.D1`; `T3S2.R2 != US.L4` | (а) | не правлю: `chan.py` входит в `code_sha` C4 (`CODE_FILES`, `K_CODE_FILES`), правка сломает ворота зарегистрированного цикла | — |

Каналы гибрида h5 — по (109) C7 ANC; объявленные каналы C4 (X h5 `T2U.Kv.r2`, L h5 `US.L4`) не менялись.

## Остаток тестировщику (класс (а))
Три теста `t4c4_chan` сверяют «наиболее точная версия» с живым FIX. Новое верное значение: сверять с `fixarch.fix_of(h)` (выпуск `f9c22c68`; там `T2U.Kv.r2` и `US.L4` — наиболее точные) либо явно ожидать живой лидер R7 (h5 X `T2S2.D1`, h22 X `T2S2.K3`, h5 L `T3S2.R2`).

## Проверено
- `pytest -q tests/test_gl3v_t4c4_*.py tests/test_gl3v_t4c5_*.py tests/test_gl3v_zakr7_*.py`: 290 passed, 3 failed (класс (а)).
- `tests/test_gl3v_t4c6*.py tests/test_gl3v_t4c7*.py`: 501 passed; остальные `t4*`: 253 passed.
- `--check` rc 0: `t4c4.rep`, `t4c4.frep`, `t4c4.h1krep`, `t4c5.rep`, `t4c6.rep`, `t4c7.rep`.
- Реестр не перерегистрировался, ряды не перезаписывались.

## ZAKR7T закрыт
`tests/test_gl3v_t4c4_chan.py::test_mutant_c4_input_from_live_fix_is_caught[5]`, `[22]` были красными: `VersionMismatch` поднимался внутри `_declared_ok(h, FA)`, а общий `caught` ловит только `AssertionError`. Правка (только тест): `pytest.raises((CH.VersionMismatch, AssertionError))`. Поимкой считается именно этот класс; посторонние исключения тест роняют. Честный путь (`fix_of(h)`, архив `f9c22c68`) проходит: `test_real_fix_declared_channels_are_most_accurate_and_sha_equal`. Проверено: `pytest -q tests/test_gl3v_t4c4_*.py tests/test_gl3v_zakr7_*.py` — 99 passed. Код не менялся.

## Латентно (не правил)
- `t4c4/h1k.py` (в `K_CODE_FILES`) вызывает `chan.check_versions(1)` на живом FIX: пока h1 не менялся, зелёно; правка файла сломает `code_sha` пар `T4C4K`.
- `t4c7/inputs.py` сверяет sha рядов и `n_inputs` с живым FIX «если версия там есть»: цикл C7 открыт, переиздание может его краснить; `rep --check` C7 и тесты на R7 зелёные.
- `t4c6`, `t4c7` `rep_cmp --check` уже сверяются по снимку (шапка sha FIX).

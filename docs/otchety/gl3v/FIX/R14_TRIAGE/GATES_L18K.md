# GATES Л18-К — таблица 2.8, LightGBM h5 `T3S2.R2`: части `actual` ↔ файлы (03.12.2026)

Короткие имена: DEV = `data/regen/gl3v/T3/T3S2.R2.h5.s42.json`, FULL = `…/T3S2.R2.full.h5.s42.json`, US = `data/regen/gl3v/U/Us.L4.h5.s42.json`, FIX = `docs/otchety/gl3v/FIX/FIX_h5.json`, PJ = `moex_volatility/models/lightgbm/params_h5.json`, SPEC = `models_v2/gl3v/t3s2/spec.py`, FIT = `models_v2/gl3v/t3s2/fit.py`, CORE/ENG = `models_v2/gl3v/t3/core.py`, `…/eng.py`.
Путь R2: `t3s2/fit.py::fit_model` → `eng.matrix` (ln(y+EPS)), `eng._params` → `core.make_params` (PJ), `eng.make_split`, `eng.PATIENCE = core.PATIENCE`.

## G1 строка → часть значения → фактический источник → назван в actual_source
| строка | часть значения | источник | назван |
|---|---|---|---|
| 7 строк HP | число (HP шага 2022) | US: `spec.hp_by_year["2022"]` | да (US) |
| 7 строк HP | «state.hp = common» | DEV: `state.hp` | да (DEV, добавлен) |
| 7 строк HP | «одно значение на все годы 2017–2026» | SPEC: `spec_of`, ветка `hp == "common"`, `range(2017, 2027)`; годы теперь берёт из текста SPEC `collect._state_source` (не литерал) | да (SPEC, добавлен) |
| n_estimators | среднее, мин, макс | DEV + FULL: `steps[].n_trees` (2017–2025) | да |
| число признаков | 23 | FIX: `versions[T3S2.R2].n_inputs` | да |
| калибровка | KL1 | FIX: `…kl` | да |
| целевая функция | «L2 (regression)», «умолчание LGBMRegressor» | FIT (`lgb.LGBMRegressor(**eng._params)`), ENG `_params`/CORE `make_params` (objective не задан) | да (FIT, ENG, CORE добавлены) |
| целевая функция | «objective и metric не заданы» | PJ (ключей нет) | да |
| целевая функция | «ln(RV + 1e-10)» | CORE `EPS = 1e-10`, ENG `matrix`: `np.log(y + EPS)` | да (CORE, ENG добавлены) |
| метрика отбора | «l2 (умолчание)», «esy=2» | US: `spec.metric`, `spec.esy`; ENG `_params` (metric задаётся только при qlike) | да (US, ENG добавлен) |
| метрика отбора | «patience 50» | CORE `PATIENCE = 50`; ENG `PATIENCE = core.PATIENCE` | да (CORE, ENG) |
| окна обучения | «split=P» | US: `spec.split` | да |
| окна обучения | «каждые 2 г.» | DEV: `state.retr` | да |
| происхождение | «state.hp = common» | DEV `state.hp` | да |
| происхождение | «HP шага 2022 из spec.hp_by_year US (spec_of)» | US, SPEC | да (SPEC добавлен) |
| версия пакета | 4.6.0 | DEV: `lightgbm` | да |

Остаточное замечание: в тексте `actual` у «целевая функция» и «метрика отбора» стоит «(t3/core.py, fit_step)» — общая подпись LightGBM-строк, закреплённая тестом `test_gl3v_r14i_tab28.py:719`; R2 исполняет аналог через `t3s2/fit.py::fit_model` + `eng`. Подпись не менялась (тесты не меняю), файлы-источники названы верно.

## G2 `git diff` 2_8_gbm.csv
Изменены только строки R2 h5 (10 из 15: 7 HP, целевая функция, метрика отбора, происхождение; 5 не тронуты). Числа не менялись. `actual` изменён только у 7 HP-строк:
- до: `<v> (одно значение на все годы 2017–2026: HP шага 2022 US.L4, state.hp = common)`
- после: `<v> (одно значение на все годы 2017–2026: state.hp = common в метаданных ряда ⇒ t3s2/spec.py:spec_of копирует HP шага 2022 US.L4 на эти годы)`
Причина: прежняя фраза приписывала `state.hp = common` файлу US; теперь утверждение разнесено по файлам (DEV, SPEC, US), годы взяты из текста `spec_of`.

## G3 мутант
`целевая функция` → источник только PJ (прежний): `t2tab.build --check` rc 1 («строки гиперпараметров снимка не совпали с пересборкой …»); честный код rc 0. Копия файла в `/Users/nilysenok/.claude/jobs/1f358ca9/tmp/l18k/collect.py.ok`, файл восстановлен.

## G4 `--check` rc 0
`t2tab.build`, `cov.build`, `tab3`, `svod.build`, `pres.build`, `otd.build`, `otd.otchet`, `fig4.build`, GL2 `build.py --check` (расхождений 0), `inputs_check.py` (42 входа). Пин 2_8 в `GL2/scripts/lib.py` → `fbf3607d8452fb8d`. Добавлен `pins_code` в SNAPSHOT (sha eng.py, t3s2/spec.py, t3s2/fit.py) и проверка в `build.check`; `pins_hard` не менялся (тест сверяет его с коммитом).

## G5 pytest (tab28 + t2tab* + cov* + r14_ch2): 229 passed, красных 0.
## G6 git status: collect.py, build.py, t_hp.py, TAB/CH2 (2_8, SNAPSHOT), COVERAGE (5), GL2 (lib.py, CH2_SOURCES.csv), этот файл.

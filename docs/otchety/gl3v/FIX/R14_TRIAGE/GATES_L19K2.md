# GATES Л19-К2 — таблица 2.8: metric у LightGBM T400 и подпись пути (03.12.2026)

Код: `models_v2/gl3v/t2tab/{t_loss,t_fitcfg,collect}.py`. Числа не менялись. Тест: снята метка `xfail` у `UPR10.LG22.T400` (`tests/test_gl3v_t2tab_r5_gbm.py`), утверждения те же.

## G1 — параметры пути по пяти версиям LightGBM (`eng._params` / `params` пути, без обучения; год 2019, seed 42)
| Версия | Путь `файл:строка` | spec.metric | metric в параметрах | Ячейка до | Верно? |
|---|---|---|---|---|---|
| UPR10.LG22.T400 | `upr10/gbm.py:54 params` → `t3/eng.py:116-125 _params` (строки 123-124: `if spec["metric"] == "qlike": p["metric"] = "None"`); `spec_of` = `t3c3.noes_spec` | qlike | 'None' | «objective и metric не заданы» | нет — исправлено |
| UPR8.LG5.GF175 | `upr8/gbm.py:145 lgb_params` → `t3s4/fit.py:55 params` → `eng._params` | l2 | нет ключа | «не заданы» | да |
| T3c5.F2f | `t3/c2core.py:72 eng._params(spec…)` | l2 | нет ключа | «не заданы» | да |
| T3S2.R2 | `t3s2/fit.py:39 eng._params` | l2 | нет ключа | «не заданы» | да |
| T3c3.F3 | `t3c3/fit.py fit_noes` → `eng._params` | qlike | 'None' | «metric='None' (…)» | да (текст не изменился) |

Подпись пути T400: было «`_train` → `params`»; в `upr10/gbm.py:104-114` `fit_year` вызывает `params(...)` (строка 109) и `_train(...)` (строки 113-114) — ни одна не вызывает другую. Стало: «`upr10/gbm.py: fit_year` вызывает `upr10/gbm.py, _train` и `upr10/gbm.py, params; params → t3/eng.py, _params → t3/core.py, make_params`». Подпись проверяется по тексту `fit_year` (`t_fitcfg.chain_text`, `LGB_CALLER`). GF175: `lgb_fit_model` (162, 164) → `lgb_params` → `params` → `_params` → `make_params` — линейная цепочка, верно.
Источник текста теперь один: `t_loss._lgb_loss_keys` по `path_metric` (снимок: `collect.lgb_hp` для версий с spec, `t_fitcfg.path_metric` для cfg-версий).

Ячейка T400 «целевая функция», до: `… objective и metric в параметрах не заданы (умолчание LGBMRegressor, объектив L2) (…params_h22.json); путь: upr10/gbm.py, _train → upr10/gbm.py, params → t3/eng.py, _params → t3/core.py, make_params; цель — t3/c2core.py, matrix2`
после: `… objective в параметрах не задан (умолчание LGBMRegressor, объектив L2); metric='None' (встроенная метрика отключена: spec.metric = qlike, t3/eng.py: _params) (…params_h22.json); путь: upr10/gbm.py: fit_year вызывает upr10/gbm.py, _train и upr10/gbm.py, params; params → t3/eng.py, _params → t3/core.py, make_params; цель — t3/c2core.py, matrix2`

## G2 — `git diff` 2_8: изменена одна строка CSV (T400, «целевая функция», столбец actual); остальные 164 ячейки побайтно прежние. SNAPSHOT.json — добавлен блок `path_metric` пяти версий.
## G3 — `--check` rc 0: t2tab.build, cov.build, tab3, svod.build, pres.build, otd.build, otd.otchet, fig4.build, GL2 `build.py --check` (расходится 0), `inputs_check.py` (42 входа). Порядок: `t2tab.build --write` → `cov.build --write` → пин 2_8 в `GL2/scripts/lib.py` (`2f777bcefe6cbbe8`) → GL2 `build.py`.
## G4 — pytest (r14i_tab28, r14h_fixh5_note, t2tab*, cov*, r14_ch2): 302 passed, 0 failed, 0 xfailed.
## G5 — `git status`: код t2tab (3), тест (метка xfail), 2_8 + SNAPSHOT, COVERAGE (4), GL2 (`CH2_SOURCES.csv`, `lib.py`), этот файл.

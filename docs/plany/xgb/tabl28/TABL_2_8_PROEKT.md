# Проект таблицы 2.8: гиперпараметры XGBoost, исходная спецификация и итоговые версии

Собрано из `TABL_2_8_PROEKT.csv` скриптом `models_v2/gl3v/xgbfix/tabl28_run.py`; значения — только из csv, у каждой ячейки в csv есть путь источника (столбцы «…: источник»). Проект: `docs/otchety/gl3v/TAB/**` и текст диссертации не правились. «Исходная» — `moex_volatility/models/xgboost/params_h*.json` (печатный ряд); «итоговая» — служебные json рядов выпуска. Диапазон — сетка поиска из таблицы docx 2.6 (`ISHODNYE.csv`); «в диапазоне: нет» — значение вне сетки диссертации.

Строк: 57; значений «не найдено»: 3.

## h = 1: итоговая версия UPR8.XG1.I120

| параметр | диапазон docx 2.6 | исходная (печатный ряд) | в диапазоне | источник значения исходной (скрипт:строка) | итоговая версия | итоговая | в диапазоне |
|---|---|---|---|---|---|---|---|
| max_depth | 3-8 | 8 | да | walk_forward_full.py:110 → params_h1.json | UPR8.XG1.I120 | 4 | да |
| learning_rate | 0.01-0.1 | 0.0301377 | да | walk_forward_full.py:110 → params_h1.json | UPR8.XG1.I120 | 0.0301377 | да |
| subsample | 0.7-0.9 | 0.552369 | нет | walk_forward_full.py:110 → params_h1.json | UPR8.XG1.I120 | 0.552369 | нет |
| colsample_bytree | 0.5-0.8 | 0.737169 | да | walk_forward_full.py:110 → params_h1.json | UPR8.XG1.I120 | 0.737169 | да |
| min_child_weight | 5-50 | 8 | да | walk_forward_full.py:110 → params_h1.json | UPR8.XG1.I120 | 8 | да |
| reg_alpha | 0-1.0 | 0.426822 | да | walk_forward_full.py:110 → params_h1.json | UPR8.XG1.I120 | 0.426822 | да |
| reg_lambda | 0-5.0 | 7.93378e-06 | да | walk_forward_full.py:110 → params_h1.json | UPR8.XG1.I120 | 7.93378e-06 | да |
| n_estimators | 500-2000 | 764 (потолок; ES patience 50) | да | walk_forward_full.py:110 → params_h1.json | UPR8.XG1.I120 | 120 (фиксировано, без ES) | нет |
| объективная функция | MSE | reg:squarederror по ln(RV + 1e-10), L2 на ln | — | — | UPR8.XG1.I120 | reg:squarederror по ln(RV + 1e-10) | — |
| метрика отбора | QLIKE (val) | RMSE на ln-шкале, ES по году Y−1, patience 50 | — | — | UPR8.XG1.I120 | не применяется: ранней остановки нет, число деревьев фиксировано | — |
| colsample_bylevel | — | 0.99788 | — | walk_forward_full.py:110 → params_h1.json | UPR8.XG1.I120 | 0.99788 | — |
| gamma | — | 0.00178437 | — | walk_forward_full.py:110 → params_h1.json | UPR8.XG1.I120 | 0.00178437 | — |
| grow_policy / max_leaves | — | не задан в params json | — | walk_forward_full.py:110 → params_h1.json | UPR8.XG1.I120 | не задан в hp ряда | — |
| число входов | — | 234 | — | — | UPR8.XG1.I120 | 120 | — |
| перечень / правило отбора входов | — | все 234 (23 собственных + 99 индексов + 80 мировых + 32 макро) | — | — | UPR8.XG1.I120 | 120 из 234: верхние по total_gain модели якоря (по обучению якоря); общих для всех якорей 24, вместе по якорям 223 | — |
| число деревьев (факт по якорям) | — | не найдено (логов best_iteration исходных прогонов нет) | — | — | UPR8.XG1.I120 | 120,0 (120–120) по 27 моделям (якорь × зерно, dev + 2022–2025); листьев 1864 | — |
| калибровка (КЛ) | — | нет | — | — | UPR8.XG1.I120 | KL1 | — |
| частота переоценки | — | каждый год (расширяющееся окно; годы < Y−1; ES по году Y−1) | — | — | UPR8.XG1.I120 | раз в 1 год | — |
| зёрна | — | 1 (random_state 42) | — | walk_forward_full.py:110 → params_h1.json | UPR8.XG1.I120 | 3 (42, 43, 44) | — |

## h = 5: итоговая версия LAD.XG5.XL6.К1

| параметр | диапазон docx 2.6 | исходная (печатный ряд) | в диапазоне | источник значения исходной (скрипт:строка) | итоговая версия | итоговая | в диапазоне |
|---|---|---|---|---|---|---|---|
| max_depth | 3-8 | 10 | нет | walk_forward_full.py:110 → params_h5.json | LAD.XG5.XL6.К1 | 1 | нет |
| learning_rate | 0.01-0.1 | 0.0123328 | да | walk_forward_full.py:110 → params_h5.json | LAD.XG5.XL6.К1 | 0.04 | да |
| subsample | 0.7-0.9 | 0.71024 | да | walk_forward_full.py:110 → params_h5.json | LAD.XG5.XL6.К1 | 0.7 | да |
| colsample_bytree | 0.5-0.8 | 0.927242 | нет | walk_forward_full.py:110 → params_h5.json | LAD.XG5.XL6.К1 | 0.6 | да |
| min_child_weight | 5-50 | 1 | нет | walk_forward_full.py:110 → params_h5.json | LAD.XG5.XL6.К1 | 20 | да |
| reg_alpha | 0-1.0 | 6.07122 | нет | walk_forward_full.py:110 → params_h5.json | LAD.XG5.XL6.К1 | 0.1 | да |
| reg_lambda | 0-5.0 | 0.0003086 | да | walk_forward_full.py:110 → params_h5.json | LAD.XG5.XL6.К1 | 1 | да |
| n_estimators | 500-2000 | 96 (потолок; ES patience 50) | нет | walk_forward_full.py:110 → params_h5.json | LAD.XG5.XL6.К1 | 200 (потолок ES) | нет |
| объективная функция | MSE | reg:squarederror по ln(RV + 1e-10), L2 на ln | — | — | LAD.XG5.XL6.К1 | reg:squarederror по ln(RV + 1e-10) | — |
| метрика отбора | QLIKE (val) | RMSE на ln-шкале, ES по году Y−1, patience 50 | — | — | LAD.XG5.XL6.К1 | RMSE на ln-шкале, блок ES — год A−1 (t⁺ ≤ 31.12.(A−1)), patience 50 | — |
| colsample_bylevel | — | 0.518802 | — | walk_forward_full.py:110 → params_h5.json | LAD.XG5.XL6.К1 | не задан в hp ряда | — |
| gamma | — | 0.00491589 | — | walk_forward_full.py:110 → params_h5.json | LAD.XG5.XL6.К1 | 0 | — |
| grow_policy / max_leaves | — | не задан в params json | — | walk_forward_full.py:110 → params_h5.json | LAD.XG5.XL6.К1 | не задан в hp ряда | — |
| число входов | — | 234 | — | — | LAD.XG5.XL6.К1 | 4 | — |
| перечень / правило отбора входов | — | все 234 (23 собственных + 99 индексов + 80 мировых + 32 макро) | — | — | LAD.XG5.XL6.К1 | jump, rv_d0, rv_m0, rv_w0 | — |
| число деревьев (факт по якорям) | — | не найдено (логов best_iteration исходных прогонов нет) | — | — | LAD.XG5.XL6.К1 | 180,1 (101–200) по 27 моделям (якорь × зерно, dev + 2022–2025); листьев 360 | — |
| калибровка (КЛ) | — | нет | — | — | LAD.XG5.XL6.К1 | KL1 (К1 → KL1; К0 → KL0) | — |
| частота переоценки | — | каждый год (расширяющееся окно; годы < Y−1; ES по году Y−1) | — | — | LAD.XG5.XL6.К1 | раз в 1 год | — |
| зёрна | — | 1 (random_state 42) | — | walk_forward_full.py:110 → params_h5.json | LAD.XG5.XL6.К1 | 3 (42, 43, 44) | — |

## h = 22: итоговая версия UPR8.XG22.L6

| параметр | диапазон docx 2.6 | исходная (печатный ряд) | в диапазоне | источник значения исходной (скрипт:строка) | итоговая версия | итоговая | в диапазоне |
|---|---|---|---|---|---|---|---|
| max_depth | 3-8 | 12 | нет | walk_forward_full.py:110 → params_h22.json | UPR8.XG22.L6 | 3 | да |
| learning_rate | 0.01-0.1 | 0.00972453 | нет | walk_forward_full.py:110 → params_h22.json | UPR8.XG22.L6 | 0.00972453 | нет |
| subsample | 0.7-0.9 | 0.64 | нет | walk_forward_full.py:110 → params_h22.json | UPR8.XG22.L6 | 0.64 | нет |
| colsample_bytree | 0.5-0.8 | 0.747355 | да | walk_forward_full.py:110 → params_h22.json | UPR8.XG22.L6 | 0.747355 | да |
| min_child_weight | 5-50 | 5 | да | walk_forward_full.py:110 → params_h22.json | UPR8.XG22.L6 | 5 | да |
| reg_alpha | 0-1.0 | 0.613749 | да | walk_forward_full.py:110 → params_h22.json | UPR8.XG22.L6 | 0.613749 | да |
| reg_lambda | 0-5.0 | 3.27562e-08 | да | walk_forward_full.py:110 → params_h22.json | UPR8.XG22.L6 | 3.27562e-08 | да |
| n_estimators | 500-2000 | 51 (потолок; ES patience 50) | нет | walk_forward_full.py:110 → params_h22.json | UPR8.XG22.L6 | 51 (потолок ES) | нет |
| объективная функция | MSE | reg:squarederror по ln(RV + 1e-10), L2 на ln | — | — | UPR8.XG22.L6 | reg:squarederror по ln(RV + 1e-10) | — |
| метрика отбора | QLIKE (val) | RMSE на ln-шкале, ES по году Y−1, patience 50 | — | — | UPR8.XG22.L6 | RMSE на ln-шкале, блок ES — год A−1 (t⁺ ≤ 31.12.(A−1)), patience 50 | — |
| colsample_bylevel | — | 0.541098 | — | walk_forward_full.py:110 → params_h22.json | UPR8.XG22.L6 | 0.541098 | — |
| gamma | — | 0.258989 | — | walk_forward_full.py:110 → params_h22.json | UPR8.XG22.L6 | 0.258989 | — |
| grow_policy / max_leaves | — | не задан в params json | — | walk_forward_full.py:110 → params_h22.json | UPR8.XG22.L6 | lossguide, max_leaves 6 | — |
| число входов | — | 234 | — | — | UPR8.XG22.L6 | 1 | — |
| перечень / правило отбора входов | — | все 234 (23 собственных + 99 индексов + 80 мировых + 32 макро) | — | — | UPR8.XG22.L6 | rv_m0 | — |
| число деревьев (факт по якорям) | — | не найдено (логов best_iteration исходных прогонов нет) | — | — | UPR8.XG22.L6 | 51,0 (51–51) по 15 моделям (якорь × зерно, dev + 2022–2025); листьев 306 | — |
| калибровка (КЛ) | — | нет | — | — | UPR8.XG22.L6 | KL0 | — |
| частота переоценки | — | каждый год (расширяющееся окно; годы < Y−1; ES по году Y−1) | — | — | UPR8.XG22.L6 | раз в 2 года | — |
| зёрна | — | 1 (random_state 42) | — | walk_forward_full.py:110 → params_h22.json | UPR8.XG22.L6 | 3 (42, 43, 44) | — |

## Источник значения исходной спецификации

Исходные значения читает прогон печатного ряда: `moex_volatility/results/final/code/walk_forward_full.py`, строка 110 — цикл по h = 1, 5, 22 открывает `moex_volatility/models/xgboost/params_h{h}.json` (графа «источник значения исходной (скрипт:строка)»). Второй файл `moex_volatility/models/xgboost/h{h}/best_params.json` ни одним скриптом не используется (чтений нет): упоминаний 2 (записей 2: moex_volatility/results/final/code/03_train_boosting.py:186; moex_volatility/results/final/code/03_train_boosting.py:236; чтений 0; поиск — `models_v2/gl3v/xgbfix/spec_orig.py (best_params_refs), roots: moex_volatility, models_v2 без xgbfix, scripts`). Его значения не те, что в `params_h*.json`: совпадает 1 из 24 числовых ячеек (графы «значение best_params.json» и «совпадает с best_params.json» — `TABL_2_8_SVERKA.csv`); в таблицу 2.8 они не входят.

## Сноска: исходные значения и диапазоны таблицы 2.6

По сверке листа С (`docs/plany/xgb/spec/S1_GIPERPARAMETRY.csv`, выписка — `TABL_2_8_SVERKA.csv`) 10 из 24 числовых значений `moex_volatility/models/xgboost/params_h*.json` лежат вне диапазонов docx-таблицы 2.6: h1 subsample = 0.552369 ∉ 0.7-0.9; h5 max_depth = 10 ∉ 3-8; h5 n_estimators = 96 ∉ 500-2000; h5 colsample_bytree = 0.927242 ∉ 0.5-0.8; h5 min_child_weight = 1 ∉ 5-50; h5 reg_alpha = 6.07122 ∉ 0-1.0; h22 max_depth = 12 ∉ 3-8; h22 n_estimators = 51 ∉ 500-2000; h22 learning_rate = 0.00972453 ∉ 0.01-0.1; h22 subsample = 0.64 ∉ 0.7-0.9. В пространстве поиска кода (`train_xgboost.py`) лежат 24 из 24. Таблица 2.6 и `params_h*.json` по этим ячейкам не согласуются; в проекте таблицы 2.8 исходные значения взяты из `params_h*.json`, диапазоны — из docx 2.6 (графа «в диапазоне» у исходных значений показывает то же по ячейкам).


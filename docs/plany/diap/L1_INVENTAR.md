# L1. Инвентаризация S5 Pivot Points и S6 VWAP — arhitektor, 04.12.2026

Статус: справка по файлам и коду, прогонов нет, параметры не выбирались. Числа перемерены 04.12.2026 чтением файлов копии `PhD_Vol_trading_gl3v_diap` (ветка `gl3-v-diap`). Пути — от корня копии. Ссылка с префиксом `c22a4b3:` — строка файла в версии коммита c22a4b3 (23.02.2026), её читает `git show c22a4b3:<путь>`.

Отступления от «что уже известно» в задании (найдено при проверке, до выводов):
- ↺ Период напечатанных чисел — 03.01.2022…30.12.2025 (1062 торговых дня), а не «2022 — 03.02.2026»: файлы `wf_positions_*`, из которых они посчитаны, 2026 года не содержат (раздел 5).
- ↺ Подход B в печати — не B из `strategies_walkforward_v4_1.py`: `wf_positions_B.parquet` — это позиции A, умноженные на множитель, общий для всех шести стратегий на (дата, бумага). Генератор файла не найден (раздел 1.2, 6).
- ↺ Описательные показатели (доходность, экспозиция, сделок в год, просадка, доля прибыльных) лежат в `descriptive/per_ticker_stats.csv` (среднее по 17 бумагам), в задании этот файл не назван.

Сокращения каталогов: `STR` = `moex_volatility/results/final/strategies`, `SCR` = `moex_volatility/scripts`. В ссылках `файл:строка` пути записаны полностью.

## 1. Цепочка: скрипт → позиции → метрики → напечатанное число

### 1.1. Схема

```
10-минутные свечи (вне репозитория)          прогнозы гибрида и HAR-J (walkforward_all_h{1,5,22}.parquet)
        │ prepare_strategy_data_v2.py                │ prepare_strategy_data_v2.py: σ = √pred_V1_Adaptive
        ▼                                            ▼
STR/data/ohlcv_daily_full.parquet            STR/data/vpred_aligned.parquet
        └──────────────┬─────────────────────────────┘
                       ▼
 strategies_walkforward_v4_1.py @ c22a4b3  (S5, S6: A, B, C, D; движки s5_rerun.py, s5s6_rerun.py;
                       │                    D — approach_d_v4 из strategies_walkforward_v4.py)
                       ▼
 STR/walkforward_v4/daily_positions.parquet → копия до добавления 2026: daily_positions_pre2026.parquet
                       │  (перекладка в формат stage: скрипт не найден)
                       ▼
 STR/walkforward/wf_positions_{A,C,D}.parquet  (= v4_1 побитово)      wf_positions_B.parquet (= A × множитель, генератор не найден)
                       │
        ┌──────────────┼──────────────────────────┐
        ▼              ▼                          ▼
 stage5_msp.py     stage5_msp.py            stage5b_perstrat_portfolio.py
 уровень 1         уровень 2                4 схемы весов
 descriptive/      msp/msp_results.csv      msp/perstrat_results.csv
 per_ticker_stats  (per_strategy, EW)       (W1_EW, W2_InvVol, W3_RiskParity, W4_MaxSharpe)
```

Корреляция S5–S6 идёт отдельной веткой: `daily_positions.parquet` → `v4_data_43.py` → `moex_volatility/output_4_3/table_2_correlation_matrix.csv`.

### 1.2. Файлы позиций (проверено сравнением файлов)

| Файл | Строк S5 / S6 | Период | Значения | Сверка |
|---|---|---|---|---|
| `STR/walkforward/wf_positions_A.parquet` | 18 021 / 18 021 | 03.01.2022 – 30.12.2025 | −1, 0, +1 | совпадает с `daily_positions_pre2026` (daily, A) по позиции и валовой доходности: доля равных 1,0, макс. расхождение 0,0 |
| `…/wf_positions_C.parquet` | 18 021 / 18 021 | то же | −1, 0, +1 | то же, 1,0 |
| `…/wf_positions_D.parquet` | 18 021 / 18 021 | то же | −1, 0, +1 | то же, 1,0 |
| `…/wf_positions_B.parquet` | 18 021 / 18 021 | то же | дробные, от −1,227 до +1,227 | с B из `daily_positions_pre2026` **не совпадает** (равных позиций 0,985 у S5 и 0,965 у S6); совпадает по знаку и по набору ненулевых дней с **A** (доля 1,0) |
| `…/wf_positions_{A,C,D}_006.parquet` | — | — | — | SHA-256 равны файлам без суффикса; `wf_positions_B_006.parquet` — другой SHA |

Ненулевых дней S5 / S6: A 192 / 556; B 192 / 556; C 120 / 392; D 128 / 419.

Что известно о B в печати. `position_B = position_A × f(дата, бумага)`; f одинаков для всех стратегий на одной (дата, бумага) — проверено на 4 583 парах, где в позиции стоят две и более стратегии. f от 0,508 до 1,227, среднее 0,990; по годам среднее 0,918 (2022), 0,972, 1,022, 1,024. Корреляция ln f с ln σ из `vpred_aligned.parquet`: −0,71 (h1), −0,91 (h5), −0,82 (h22); наклон ln f по ln σ_h5 внутри бумаги −0,43…−0,46. По виду это масштаб размера позиции, обратный прогнозу волатильности на пяти днях. Ни один скрипт репозитория такой файл не пишет:
- `moex_volatility/scripts/stage3b_reoptimize_b.py:640-646` пишет файл с тем же именем, но позиции там ±1 (`moex_volatility/scripts/stage3b_reoptimize_b.py:181`), и число активных дней другое (в `STR/walkforward/wf_B_results.csv` экспозиция S5 0,54 %, в печати 1,1 %);
- `moex_volatility/scripts/stage3_walkforward.py:1511` пишет `wf_positions_{approach}{suffix}.parquet` своим B (`_apply_B_numba`, ±1);
- `moex_volatility/scripts/bootstrap_significance.py:134-145` масштабирует по реализованной волатильности с обрезкой до [−1; 1] — в файле есть значения больше 1.

Следствие: напечатанные Шарпы B (S5 1,23; S6 2,03) — это подход A с переменным размером позиции, а не «σ вместо ATR в стопах». Сделок в год и доля прибыльных у B в `per_ticker_stats.csv` равны A во всех 34 строках (17 бумаг × 2 стратегии); средние 0,735 и 57,806 у S5, 1,976 и 61,388 у S6.

Перекладка `daily_positions.parquet` → `wf_positions_{A,C,D}.parquet` (имена `S5_PivotPoints` → `S5`, `test_year` → `year`, только daily и 2022–2025) в репозитории не найдена. `STR/walkforward/wf_A_results.csv` содержит `train_sharpe = 0`, `tpy = 0`, `n_trades = 0` во всех строках — его писал не `stage3_walkforward.py`.

### 1.3. Напечатанные показатели: файл и колонка

Фильтр во всех строках: `comm_label = inst` (`comm = 0.0005`).

| Показатель | Напечатано S5 / S6 | Файл | Колонка, строка | В файле S5 / S6 |
|---|---|---|---|---|
| Шарп A | 1,28 / 2,06 | S5: `STR/msp/perstrat_results.csv`; S6: `STR/msp/msp_results.csv` | S5: `sharpe_excess`, `approach=A`, `weight_scheme=W2_InvVol`; S6: `sharpe`, `level=per_strategy`, `approach=A` | 1,279 / 2,059 |
| Шарп B | 1,23 / 2,03 | `STR/msp/msp_results.csv` | `sharpe`, `level=per_strategy`, `approach=B` | 1,230 / 2,031 |
| Шарп C | 1,39 / 2,31 | S5: `perstrat_results.csv`; S6: `msp_results.csv` | S5: `sharpe_excess`, `C`, `W3_RiskParity`; S6: `sharpe`, `C` | 1,391 / 2,306 |
| Шарп D | 1,39 / 2,47 | S5: `perstrat_results.csv`; S6: `msp_results.csv` | S5: `sharpe_excess`, `D`, `W3_RiskParity`; S6: `sharpe`, `D` | 1,388 / 2,468 |
| Доходность, % годовых | 1,8 / 3,7 | `STR/descriptive/per_ticker_stats.csv` | среднее `ann_ret_pct` по 17 бумагам, `approach=A` | 1,843 / 3,705 |
| Экспозиция, % | 1,1 / 3,1 | то же | среднее `exposure` | 1,071 / 3,088 |
| Сделок в год | 0,7 / 2,0 | то же | среднее `trades_yr` | 0,735 / 1,976 |
| Просадка, % | −1,9 / −4,7 | то же | среднее `max_dd_pct` (в файле со знаком плюс) | 1,865 / 4,663 |
| Доля прибыльных, % | 57,8 / 61,4 | то же | среднее `win_rate` | 57,806 / 61,388 |
| Корреляция S5–S6, A | 0,21 | `moex_volatility/output_4_3/table_2_correlation_matrix.csv` | ячейка S5 × S6 | 0,2135 |

Примечания к таблице.
- Шарп S5 при равных весах в тех же файлах: A 1,217; B 1,230; C 1,182; D 1,221 (`msp_results.csv`). Напечатанные A, C, D у S5 совпадают со строками `best_weight=True` в `perstrat_results.csv` (A — W2_InvVol, C и D — W3_RiskParity). У B строка `best_weight=True` — W2_InvVol со значением 1,288, а напечатано 1,23 (равные веса). То есть в одной строке таблицы диссертации у S5 стоят три разные схемы весов. У S6 во всех подходах `best_weight=True` у равных весов, и печать равна `msp_results.csv`.
- Те же пять описательных чисел зашиты константами в `moex_volatility/scripts/fig_4_1_4_2.py:38-42`; заголовок скрипта называет период «OOS 2022-2026» (`moex_volatility/scripts/fig_4_1_4_2.py:4`), файл-источник этого периода не содержит.
- Корреляция 0,214 (по 2022–2025) есть и в `STR/walkforward_v4/tables/strategy_returns_daily.csv` (колонки `S5_PivotPoints`, `S6_VWAP`, 1062 строки), она же в таблице 4.21 файла `STR/chapter4_tables.docx`. Обе версии округляются до 0,21; какая из двух напечатана, по репозиторию не установить.
- В `STR/chapter4_tables.docx` (таблица 4.5) у S5 доходность 1,90 и сделок в год 0,73, у S6 3,81 и 1,99 — это другая, более ранняя версия, с печатью 1,8 / 3,7 не совпадает.

### 1.4. Формулы по коду

Общее для всех трёх уровней: чистая доходность бумаги `net[t] = daily_gross_return[t] − |pos[t] − pos[t−1]|·comm`, первая разность от нуля (`moex_volatility/scripts/stage5_msp.py:122-125`, `moex_volatility/scripts/stage5_msp.py:190-193`, `moex_volatility/scripts/stage5b_perstrat_portfolio.py:242-245`). `daily_gross_return = pos[t]·ln(close[t+1]/close[t])` (`moex_volatility/scripts/strategies_walkforward_v4_1.py:1177-1178`, `moex_volatility/scripts/strategies_walkforward_v4_1.py:1441-1442`).

Уровень 1, по бумаге (`compute_per_ticker_stats`):
- число лет `n_years = n/252` (`moex_volatility/scripts/stage5_msp.py:127`);
- экспозиция — среднее `|pos|` (`moex_volatility/scripts/stage5_msp.py:134`);
- сделок в год — число переходов из нуля в ненулевую позицию, делённое на `n_years` (`moex_volatility/scripts/stage5_msp.py:137-138`); сделка, открытая в первый день ряда, и разворот без выхода в ноль не считаются;
- просадка — максимум `cummax(cumsum(net)) − cumsum(net)`, в процентах (`moex_volatility/scripts/stage5_msp.py:141-144`);
- доля прибыльных — доля **дней в позиции** с `net > 0`, а не доля прибыльных сделок (`moex_volatility/scripts/stage5_msp.py:147-148`); у бумаги без единой позиции записывается 0;
- доходность — `sum(net)/n_years·100` (`moex_volatility/scripts/stage5_msp.py:151-152`), без ставки на свободный капитал.

Напечатанное значение — простое среднее этих величин по 17 бумагам. У S5 в подходе A три бумаги (AFLT, HYDR, MTSS) не имеют ни одной позиции за период; их нули входят в среднее доли прибыльных и сделок в год. Всего входов по формуле уровня 1: S5 — 53 на 14 бумагах, S6 — 141 на 17 бумагах (счёт по `wf_positions_A.parquet`).

Уровень 2, портфель стратегии при равных весах (`build_portfolio_returns`, `compute_metrics`):
- доходность портфеля и экспозиция — среднее по бумагам, присутствующим на дату (`moex_volatility/scripts/stage5_msp.py:206-210`);
- ставка: `rf_daily = key_rate/365`, `cal_days` — календарные дни от предыдущей даты (`moex_volatility/scripts/stage5_msp.py:213-219`);
- доход на свободный капитал `fdr = max(0, 1 − exposure)·rf_daily·cal_days` (`moex_volatility/scripts/stage5_msp.py:227`); `total = portfolio_return + fdr − margin_cost`, `excess = total − rf_daily·cal_days` (`moex_volatility/scripts/stage5_msp.py:232-233`);
- **Шарп = mean(excess)·√252 / std(total, ddof=1)** — в знаменателе полная доходность, а не избыточная (`moex_volatility/scripts/stage5_msp.py:267-268`);
- в `msp_results.csv` колонка `max_dd` (0,29 / 0,54) и `ann_ret` (15,67 / 17,27) считаются по `total`, то есть вместе со ставкой на свободный капитал (`moex_volatility/scripts/stage5_msp.py:259-261`, `moex_volatility/scripts/stage5_msp.py:289-292`); к напечатанным −1,9 / −4,7 и 1,8 / 3,7 они отношения не имеют.

Уровень 2 с весами (`build_weighted_portfolio`): веса по бумагам оцениваются на днях до 1 января тестового года (`moex_volatility/scripts/stage5b_perstrat_portfolio.py:290-292`); файл позиций начинается с 2022 года, поэтому для 2022 года обучающих строк нет и берутся равные веса (`moex_volatility/scripts/stage5b_perstrat_portfolio.py:301-305`). W2 — обратная волатильность (`moex_volatility/scripts/stage5b_perstrat_portfolio.py:107-111`), W3 — равный вклад в риск (`moex_volatility/scripts/stage5b_perstrat_portfolio.py:114-138`). Шарп — та же формула (`moex_volatility/scripts/stage5b_perstrat_portfolio.py:387-388`). Проверка по сохранённым рядам `STR/msp/perstrat_daily_returns/`: `S5_A_W2_InvVol_inst.csv` даёт 1,2794; `S5_C_W3_RiskParity_inst.csv` — 1,3912; `S5_A_inst.csv` — 1,2169; `S6_A_inst.csv` — 2,0590.

Корреляция S5–S6 (`table_2_correlation_matrix`): позиции `daily_positions.parquet`, daily, подход A, `test_year` из списка 2022…2026 (`moex_volatility/scripts/v4_data_43.py:26-27`, `moex_volatility/scripts/v4_data_43.py:114-116`); чистая доходность при комиссии 0,0005; по каждой стратегии — среднее по бумагам с заполнением пропусков нулём; корреляция Пирсона дневных рядов (`moex_volatility/scripts/v4_data_43.py:118-143`). `stage6_correlations.py` пару S5–S6 не считает: он даёт только среднее попарных корреляций шести стратегий по бумаге (`moex_volatility/scripts/stage6_correlations.py:173-198`) и читает `daily_positions.parquet` за 2020–2026 (`moex_volatility/scripts/stage6_correlations.py:34`).

### 1.5. Участвуют ли мартовские прогоны

Нет — для A, C, D. Напечатанные числа S5/S6 считаются из `wf_positions_{A,C,D}.parquet`, а они побитово равны позициям `strategies_walkforward_v4_1.py` от 23.02.2026. Мартовский конвейер — другой код со своими генераторами S5/S6 (`moex_volatility/scripts/stage3_walkforward.py:312-340`) и суженной сеткой `walkforward_v4/narrowed_grid_v2.json` (`moex_volatility/scripts/stage3_walkforward.py:68`); его результаты лежат отдельно: `STR/walkforward/stage3_wf_{A,B,C,D}_00{5,6}_results.csv`, `STR/grids/`, `STR/test_phases/`, `STR/bcd_test/`, `STR/walkforward_v4/grid_scan_*`, `final_grid.json`, `STR/FINAL_GRIDS.txt`. У мартовского A средний по бумагам и годам Шарп S5 −0,19, S6 −0,51 (`stage3_wf_A_005_results.csv`) — с печатью не связано. Про B см. 1.2: генератор не найден, отнести его к февральскому или мартовскому коду нельзя.

## 2. Сетки

Таблиц 2.16, 2.17, 2.18–2.25 диссертации в репозитории нет. Просмотрено: `docs/dissertaciya/chernovik_wf_gl2_gl4.md` (121 строка, только протокол walk-forward), `moex_volatility/results/DISSERTATION_AUDIT_REPORT.md`, `DISSERTATION_AUDIT_V2.md`, `DISSERTATION_FINAL_RESULTS.md`, `moex_volatility/dissertation_materials/` (рисунки и скрипты глав 3 и 4), `STR/chapter4_tables.docx` (таблицы 4.1–4.28, результаты), поиск по `*.md`, `*.txt`, `*.tex` строк «Таблица 2.16» … «Таблица 2.25» — ноль совпадений. Файла `Диссертация_Лысенок_правки_5.docx`, на который ссылается `docs/fastbt_spec.md`, в копии нет. Сверка с таблицами диссертации не выполнена; ниже сетки по коду версии, давшей позиции.

### 2.1. S5 Pivot Points, подход A (дневной)

Сигнальная сетка — 12 точек (`moex_volatility/scripts/s5_rerun.py:484-488`):

| Параметр | Значения |
|---|---|
| `pivot_period` | weekly, monthly |
| `pivot_type` | classic, fibonacci |
| `filter_set` | 2, 3, 4 |

Уровни считаются по максимуму, минимуму и закрытию предыдущей ISO-недели или месяца (`moex_volatility/scripts/s5_rerun.py:68-84`, `moex_volatility/scripts/s5_rerun.py:87-130`, `moex_volatility/scripts/s5_rerun.py:133-172`). Вход в длинную при `close < S1`, в короткую при `close > R1`; выход по сигналу — пересечение P (`moex_volatility/scripts/s5_rerun.py:253-254`, `moex_volatility/scripts/s5_rerun.py:288-295`). Фильтры: набор 2 — ADX < 30 и |наклон SMA20| < 0,02; набор 3 — плюс `vol_regime` < 0,95; набор 4 — ADX < 25, ширина полос Боллинджера ниже 30-го перцентиля, |наклон| < 0,01, `vol_regime` < 0,9; во всех — фильтр объёма (`moex_volatility/scripts/s5_rerun.py:262-283`).

Сетка управления позицией — 504 точки: 216 по уровням и 288 по ATR.

| Вариант | Параметр | Значения | Где |
|---|---|---|---|
| по уровням (216) | `sl_target` | next_level, next_level_half | `moex_volatility/scripts/s5_rerun.py:496-503` |
| | `tp_target` | P, next_R, half_to_next | |
| | `buffer` | 0; 0,1; 0,2 | |
| | `max_hold` | 5, 8, 10 | |
| | `breakeven` | нет, да (порог 0,5 от расстояния до тейка) | |
| | `cooldown_bars` | 0, 5 | |
| по ATR (288) | `sl_mult` | 0,3; 0,5; 0,75 | `moex_volatility/scripts/s5_rerun.py:514-521` |
| | `tp_mult` | 0,3; 0,5; 0,75; 1,0 | |
| | `max_hold` | 5, 8, 10 | |
| | `breakeven_trigger` | нет; 1,0 | |
| | `cooldown_bars` | 0, 5 | |
| | `time_decay` | нет, да | |

Выход по ADX > 30 зашит константой в вызове движка (`moex_volatility/scripts/strategies_walkforward_v4_1.py:373-376`, `moex_volatility/scripts/strategies_walkforward_v4_1.py:380-383`).

### 2.2. S6 VWAP, подход A (дневной)

Сигнальная сетка — 128 точек (`moex_volatility/scripts/s5s6_rerun.py:419-424`):

| Параметр | Значения |
|---|---|
| `vwap_window` | 5, 10, 20, 60 |
| `dev_mult` | 0,5; 1,0; 1,5; 2,0 |
| `filter_set` | 1, 2, 3, 4 (набор 1 — только ADX < 35) |
| `dir_bias` | OFF, ON |

VWAP — скользящий по окну, отклонение — стандартное отклонение `close − VWAP` за то же окно (`moex_volatility/scripts/s5s6_rerun.py:201-214`). Вход: `close < VWAP − m·dev` (длинная), `close > VWAP + m·dev` (короткая); выход по сигналу — `|close − VWAP| < 0,5·dev` (`moex_volatility/scripts/s5s6_rerun.py:228-229`, `moex_volatility/scripts/s5s6_rerun.py:275`). `dir_bias=ON`: длинные только при MA50 > MA200, короткие только при MA50 < MA200 (`moex_volatility/scripts/s5s6_rerun.py:264-269`, `c22a4b3:moex_volatility/scripts/strategies_walkforward.py:464-473`).

Сетка управления позицией — 264 точки: ATR 216 (`sl_mult` 0,75; 1,0; 1,5 × `tp_mult` 0,75; 1,0; 1,5 × `max_hold` 5, 8, 10 × безубыток нет / 1,0 × пауза 0 / 5 × `time_decay` нет / да; `moex_volatility/scripts/s5s6_rerun.py:435-438`) и полосы VWAP 48 (`sl_dev` 1,5; 2,0; 2,5; 3,0 × `max_hold` 5, 8, 10 × безубыток нет / да × пауза 0 / 5; `moex_volatility/scripts/s5s6_rerun.py:445-450`).

### 2.3. Слой исполнения (A, обе стратегии)

24 точки: `consec_entry` 1, 2 × `min_hold` 0, 5 × `cooldown_bars` 0, 10 × `min_strength` 0; 0,3; 0,5 (`moex_volatility/scripts/strategies_walkforward_v4.py:282-287`). Сила сигнала: S5 — `min(dist/|R1−S1|, 1)` (`moex_volatility/scripts/strategies_walkforward_v4_1.py:244-248`), S6 — `min(|close−VWAP|/(2·dev), 1)` (`moex_volatility/scripts/strategies_walkforward_v4_1.py:466-469`).

### 2.4. Надстройка B (в коде v4_1; в печать не вошла — см. 1.2)

Сетка диапазонных стратегий — 1125 точек (`c22a4b3:moex_volatility/scripts/strategies_walkforward.py:158-163`): `k_sl` 0,5; 0,75; 1,0; 1,5; 2,0 × `ratio` 0,5; 1,0; 1,5; 2,0; 3,0 × `k_be` нет; 0,5; 1,0; 1,5; 2,0 × `gamma_hold` нет; 0,5; 1,0 × `horizon` h1, h5, h22. Стоп и тейк: `close·(1 ∓ k_sl·σ)`, `close·(1 ± k_sl·ratio·σ)` (`c22a4b3:moex_volatility/scripts/strategies_walkforward.py:1432-1433`); срок удержания `10·(σ_med/σ)^γ` в пределах [3; 30] (`c22a4b3:moex_volatility/scripts/strategies_walkforward.py:1437-1439`, базовый срок 10 — `moex_volatility/scripts/strategies_walkforward_v4_1.py:674`).

### 2.5. Надстройка C

Маска режима по рангу σ в скользящем окне; для диапазонных стратегий — полоса `lo ≤ ранг ≤ hi` (`c22a4b3:moex_volatility/scripts/strategies_walkforward.py:1956`, `c22a4b3:moex_volatility/scripts/strategies_walkforward.py:1970-1972`).

| Параметр | Значения | Где |
|---|---|---|
| полоса | (0,3; 0,7), (0,25; 0,75), (0,2; 0,8), (0,35; 0,65), (0,15; 0,85), (0,4; 0,6), (0,1; 0,9), (0,45; 0,55) — 8 | `c22a4b3:moex_volatility/scripts/strategies_walkforward.py:170-171`, `moex_volatility/scripts/strategies_walkforward_v4_1.py:113` |
| окно ранга | 126, 252, 504 | `c22a4b3:moex_volatility/scripts/strategies_walkforward.py:172` |
| горизонт | h1, h5, h22 | `c22a4b3:moex_volatility/scripts/strategies_walkforward.py:173` |
| направление σ | OFF, rise, fall (приращение за 5 дней) | `c22a4b3:moex_volatility/scripts/strategies_walkforward.py:174` |
| `term_filter` | нет, да (при h22 «да» пропускается) | `c22a4b3:moex_volatility/scripts/strategies_walkforward.py:175` |
| гистерезис | 0, 10 | `c22a4b3:moex_volatility/scripts/strategies_walkforward.py:176` |

Перебирается 720 точек (`moex_volatility/scripts/strategies_walkforward_v4_1.py:874-904`). Для диапазонных стратегий гистерезис и `term_filter` на маску не влияют (`c22a4b3:moex_volatility/scripts/strategies_walkforward.py:1985-1992`), различных масок 8 × 3 × 3 × 3 = 216. Ограничения: экспозиция ≥ 2 % и ≥ 3 сделок в год на маске отбора; затем 1 % и 1; затем «C = A» (`moex_volatility/scripts/strategies_walkforward_v4_1.py:108-111`, `moex_volatility/scripts/strategies_walkforward_v4_1.py:929-943`).

### 2.6. Надстройка D

Бинарный затвор: `gate = scale ≥ порог`, позиция `A·gate`, размер не масштабируется (`moex_volatility/scripts/strategies_walkforward_v4.py:939-941`).

| Вариант | Параметр | Значения | Где |
|---|---|---|---|
| целевая волатильность (6480) | `target_vol` | 0,05; 0,10; 0,15; 0,20; 0,30 | `c22a4b3:moex_volatility/scripts/strategies_walkforward.py:181-187` |
| | `max_lev` | 1, 2, 3 | |
| | `gamma` | 0,5; 1,0; 1,5 | |
| | `vol_floor` | нет; 0,10 | |
| | `vol_cap` | нет; 0,60 | |
| | `smooth_span` | нет, 5, 20 | |
| | `horizon` | h1, h5, h22 | |
| | порог затвора | 0,3; 0,5; 0,7; 1,0 | `moex_volatility/scripts/strategies_walkforward_v4.py:896` |
| обратная волатильность (324) | окно | 63, 126, 252 | `c22a4b3:moex_volatility/scripts/strategies_walkforward.py:188` |
| | `max_lev`, `smooth_span`, `horizon`, порог | как выше | `moex_volatility/scripts/strategies_walkforward_v4.py:949-966` |

`scale = (target_vol/σ)^γ` либо `(1/σ)/среднее(1/σ)` за окно, сверху `max_lev` (`c22a4b3:moex_volatility/scripts/strategies_walkforward.py:2162-2188`). σ в файле прогнозов дневная (порядка 0,017), а `target_vol`, `vol_floor`, `vol_cap` заданы в годовом масштабе.

### 2.7. Размеры

| Стратегия | Сигналов | Управление | Фаза 1 (каждая вторая точка управления) | Слой исполнения | B | C | D |
|---|---|---|---|---|---|---|---|
| S5 | 12 | 504 | 12 × 252 = 3024 | 24 | 1125 | 720 | 6804 |
| S6 | 128 | 264 | 128 × 132 = 16 896 | 24 | 1125 | 720 | 6804 |

## 3. Выбранные параметры

### 3.1. Как выбираются

Подход A, для каждого тестового года Y отдельно (`approach_a_s5_v41`, `approach_a_s6_v41`):
1. Окно отбора — бары от 200-го (`WARMUP`, `c22a4b3:moex_volatility/scripts/strategies_walkforward.py:48`) до `train_end` (`moex_volatility/scripts/strategies_walkforward_v4_1.py:207-212`, `moex_volatility/scripts/strategies_walkforward_v4_1.py:426-431`). Окно расширяющееся, шаг один год.
2. Метрика — Шарп чистой доходности по всем барам окна, **комиссия 0,40 % на сторону**, без ставки: `mean(net)/std(net, ddof=1)·√252` (`moex_volatility/scripts/strategies_walkforward_v4.py:359-372`, `moex_volatility/scripts/strategies_walkforward_v4.py:115`).
3. Фаза 1: все сигнальные точки × каждая вторая точка управления; фильтр «Шарп > 0, просадка > −30 %, экспозиция > 5 %, ≥ 1 сделки в год»; если не прошёл никто — десять лучших по Шарпу; остаётся 50 (`moex_volatility/scripts/strategies_walkforward_v4_1.py:251-272`, `moex_volatility/scripts/strategies_walkforward_v4_1.py:105`).
4. Фаза 2: соседи ±1, ±2 по индексу в списке точек управления; остаётся 20 (`moex_volatility/scripts/strategies_walkforward_v4_1.py:283-305`).
5. Фаза 3: 20 × 24 точки слоя исполнения; остаётся 10 лучших (`moex_volatility/scripts/strategies_walkforward_v4_1.py:320-333`).
6. Голосование десяти: `ens = (mean|pos_k| > 0,5)·sign(Σ pos_k)` (`moex_volatility/scripts/strategies_walkforward_v4_1.py:353-356`, `moex_volatility/scripts/strategies_walkforward_v4_1.py:567-570`).

Подходы C и D: одна точка — максимум того же Шарпа (комиссия 0,40 %) по маске отбора; строгое «больше», при равенстве выигрывает первая в порядке циклов (`moex_volatility/scripts/strategies_walkforward_v4_1.py:863-872`, `moex_volatility/scripts/strategies_walkforward_v4.py:942-946`). На вход идёт ансамбль A того же года Y (`moex_volatility/scripts/strategies_walkforward_v4_1.py:1223`, `moex_volatility/scripts/strategies_walkforward_v4_1.py:1227`). Подход B в v4_1 — одна точка на ансамбле десяти сигналов A (`moex_volatility/scripts/strategies_walkforward_v4_1.py:660-686`).

### 3.2. Был ли выбор на тестовом периоде — да

Функция границ года возвращает пару (индекс 1 января Y; индекс 1 января Y+1) (`c22a4b3:moex_volatility/scripts/strategies_walkforward.py:1753-1758`). Во всех масках берётся **второй** элемент:

| Что | Окно отбора для тестового года Y | Где |
|---|---|---|
| A, S5 | от 200-го бара (март–апрель 2015) до 1 января Y+1 — тестовый год Y входит целиком | `moex_volatility/scripts/strategies_walkforward_v4_1.py:207` |
| A, S6 | то же | `moex_volatility/scripts/strategies_walkforward_v4_1.py:426` |
| B, S5 и S6 | от 1 января 2021 до 1 января Y+1 | `moex_volatility/scripts/strategies_walkforward_v4_1.py:617-621`, `moex_volatility/scripts/strategies_walkforward_v4_1.py:731-735` |
| C | от 1 января 2021 до 1 января Y+1 | `moex_volatility/scripts/strategies_walkforward_v4_1.py:918-923` |
| D | от 1 января 2021 до 1 января Y+1 | `moex_volatility/scripts/strategies_walkforward_v4.py:907-915` |
| горизонт прогноза в B, C, D | выбирается на той же маске вместе с остальными параметрами | `moex_volatility/scripts/strategies_walkforward_v4_1.py:661-662`, `moex_volatility/scripts/strategies_walkforward_v4_1.py:846-847`, `moex_volatility/scripts/strategies_walkforward_v4.py:930-931` |
| схема весов у S5 (A, C, D в печати) | флаг `best_weight` — максимум `sharpe_trading` за весь период 2022–2025 | `moex_volatility/scripts/stage5b_perstrat_portfolio.py:506-511` |

Итог по фактам: параметры каждого тестового года 2022, 2023, 2024, 2025 подобраны на окне, включающем этот год; напечатанная схема весов у S5 выбрана по результату на всём тестовом периоде. Сами веса бумаг в W2 и W3 оценены на днях до тестового года (раздел 1.4), для 2022 года веса равные.

Дополнительно: в записываемый файл попадают только бары года Y (`moex_volatility/scripts/strategies_walkforward_v4_1.py:1435-1437`), тестовый прогон идёт до 1 января Y+2 (`moex_volatility/scripts/strategies_walkforward_v4_1.py:208`). Состояние сделок на 1 января Y порождено параметрами года Y на всей истории, а не переносится из года Y−1.

### 3.3. Где сохранены выбранные точки

Не сохранены. `process_ticker_v41` принимает списки параметров только для передачи из A в B и отбрасывает параметры B, C, D (`moex_volatility/scripts/strategies_walkforward_v4_1.py:1211-1229`, `moex_volatility/scripts/strategies_walkforward_v4_1.py:1237-1257`); в файл пишутся только позиции (`moex_volatility/scripts/strategies_walkforward_v4_1.py:1624-1626`). Выбранные точки A (10 троек «сигнал, управление, слой исполнения» на бумагу и год) и точки C, D по бумагам и годам восстановить можно только повторным прогоном кода c22a4b3 — это лист L3.

Единственное сохранённое — горизонты: `STR/walkforward_v4/tables/v4_horizon_selections.csv` (раздел 4). `STR/walkforward_v4/trade_log.parquet` содержит сделки S5/S6 прежнего конвейера v4 (51 242 строки S5 daily A — по десяти конфигурациям), строк C для S5/S6 в нём нет; к позициям печати он не относится. `STR/walkforward/wf_B_results.csv` хранит параметры B из `stage3b_reoptimize_b.py` — не того B, что в печати.

## 4. Прогнозы по подходам

### 4.1. Файл прогнозов

| Файл | SHA-256 | Строк | Период | Содержимое |
|---|---|---|---|---|
| `STR/data/vpred_aligned.parquet` | `8906a88bd9c1f9e38f0c40af0310fa7bcee54903679a91df62544b222def0e1d` | 39 934 | 03.01.2017 – 02.02.2026 | `date, ticker, sigma_h1, sigma_h5, sigma_h22`; σ = √`pred_V1_Adaptive` |
| `STR/data/vpred_aligned_harj.parquet` | `3b4e5525055f17b3478e5a277f9ade1f71ad7da685bfe90fa55a8c85f0c4f2bc` | 39 934 | 03.01.2017 – 02.02.2026 | те же поля; σ = √`pred_HAR-J` |
| `moex_volatility/results/final/data/predictions_walkforward/walkforward_all_h1.parquet` | `3288bb9fe10a8dc77627ad0c720587bcc9b485fb6eec77568c1b93b15e900dfe` | 39 930 | 03.01.2017 – 02.02.2026 | `date, ticker, year, rv_actual, pred_HAR-J, pred_XGBoost, pred_LightGBM, pred_V1_Adaptive` |
| `…/walkforward_all_h5.parquet` | `5dfa9cbf66896ee7ea3e8b65d6fb67dc1f0ffd4d55da15b431deefbf6710c507` | 39 862 | 03.01.2017 – 29.01.2026 | то же |
| `…/walkforward_all_h22.parquet` | `1c338564df8c2fdc87000d4b5785e6bb8385e804e3f2f7c1309a785dc997a4cf` | 39 573 | 03.01.2017 – 12.01.2026 | то же |
| `STR/data/ohlcv_daily_full.parquet` | `5453fb8f15b96ffbf7ecb4944db659161f29caef521fb15263a474e9168ca400` | 50 906 | 09.06.2014 – 03.02.2026 | дневные бары, 17 бумаг, 2978–2998 баров на бумагу |

Проверено слиянием по (дата, бумага): `sigma_h{1,5,22}` в `vpred_aligned.parquet` равны `sqrt(clip(pred_V1_Adaptive, 0))` из трёх файлов `walkforward_all_h*` с расхождением 0,0; `vpred_aligned_harj.parquet` так же равен `sqrt(pred_HAR-J)` из тех же файлов. Файл `walkforward_all_h5_corrected.parquet` (другой SHA) в сборке не участвует: сборщик читает имя без суффикса (`moex_volatility/scripts/prepare_strategy_data_v2.py:122-134`). Пропуски в `vpred_aligned`: h1 — 4, h5 — 72, h22 — 361 (последние дни ряда, где прогноза дальнего горизонта ещё нет).

Версия модели: `pred_V1_Adaptive` — гибрид `hybrid_adaptive`, годовое переобучение; колонки собраны из файлов `{модель}_h{h}_annual.parquet` (`moex_volatility/scripts/update_final.py:37-41`, `moex_volatility/scripts/update_final.py:133-152`). Как именно построены сами `hybrid_adaptive_h*_annual.parquet`, в этом листе не разбиралось.

Файл подаётся в стратегии единственным путём (`c22a4b3:moex_volatility/scripts/strategies_walkforward.py:2879`); `vpred_aligned_harj.parquet` не читает ни один скрипт каталога `moex_volatility/scripts`.

### 4.2. Какой горизонт в каком подходе

Горизонт не задан заранее: он элемент сетки и выбирается вместе с остальными параметрами для каждой тройки (стратегия, бумага, год) по максимуму Шарпа на маске отбора (раздел 3.2). Версия модели во всех подходах одна — гибрид V1_Adaptive.

Распределение по `STR/walkforward_v4/tables/v4_horizon_selections.csv` (SHA-256 `9366964d2cc2691e8e82f9a739d767da8504a1d11ef8ca549e78bbdd5d7d1794`; 68 строк на ячейку = 17 бумаг × 4 года; колонки `strategy, approach, ticker, test_year, horizon`):

| Стратегия | Подход | h1 | h5 | h22 | «?» |
|---|---|---|---|---|---|
| S5 | B (v4_1, не печать) | 56 | 9 | 3 | 0 |
| S5 | C | 9 | 4 | 3 | 52 |
| S5 | D | 54 | 9 | 5 | 0 |
| S6 | B (v4_1, не печать) | 49 | 11 | 8 | 0 |
| S6 | C | 18 | 16 | 10 | 24 |
| S6 | D | 34 | 13 | 21 | 0 |

«?» — запасной вариант «C = A»: ни одна маска не прошла ограничения, параметры записаны как `{"_fallback": "A"}` без горизонта (`moex_volatility/scripts/strategies_walkforward_v4_1.py:939-943`, `moex_volatility/scripts/v4_extract_horizons.py:187-191`). У S5 это 52 из 68 единиц: в них позиции C равны позициям A. По годам у S5: 2022 — 10, 2023 — 14, 2024 — 14, 2025 — 14.

Сверка «?» с файлами печати (`wf_positions_A.parquet` против `wf_positions_C.parquet`, единица — бумага и год):

| Стратегия | Единиц всего | С позициями в A | Из них «?» (C = A) | Из них с выбранной маской | Маска изменила позиции |
|---|---|---|---|---|---|
| S5 | 68 | 28 | 14 — во всех 14 позиции C равны A | 14 | в 11 единицах (в 3 маска ничего не срезала) |
| S6 | 68 | 53 | 12 — во всех 12 позиции C равны A | 41 | в 37 единицах (в 4 маска ничего не срезала) |

То есть отличие C от A у S5 создают 11 единиц «бумага, год» (NVTK 2022–2024, PHOR 2022, 2024, 2025, TATN 2023–2025, LSRG 2025, SBER 2022); в остальных 40 единицах у A нет ни одной позиции.

Оговорка к таблице горизонтов: файл получен не при построении позиций, а повторным прогоном `v4_extract_horizons.py` («Re-runs the pipeline … capturing params that were discarded», `moex_volatility/scripts/v4_extract_horizons.py:2-3`). С позициями печати он согласуется в проверенной части (все «?» дают C = A), но совпадение выбранных горизонтов по каждой единице не проверялось; при выборе по строгому «больше» ничьи между горизонтами (у D их много, раздел 2.6) решает порядок циклов, поэтому распределение D отражает и порядок h1 → h5 → h22.

Про B в печати: множитель сильнее всего связан с σ_h5 (раздел 1.2), но формула и горизонт не установлены.

### 4.3. Выравнивание по датам

- Бар t получает строку прогноза с наибольшей датой ≤ даты бара: `searchsorted(vp_dates, bar_dates, side="right") − 1` (`moex_volatility/scripts/strategies_walkforward_v4_1.py:1196-1199`). Бары до 03.01.2017 получают NaN; маска C на них закрыта, затвор D подставляет 1e-6 (`c22a4b3:moex_volatility/scripts/strategies_walkforward.py:2173`).
- Что известно в момент решения (проверено на SBER, h1, файл `walkforward_all_h1.parquet`): `rv_actual` в строке t коррелирует с (ln H/L)² дня t+1 на 0,977 — цель прогноза строки t есть день t+1. Сам прогноз строки t сильнее всего связан с (ln H/L)² дня t−1 (0,695), с днём t слабее (0,495), с днём t+1 — 0,290. По виду, прогноз строки t построен по данным до дня t−1 включительно.
- Решение на баре t принимается по `close[t]` и исполняется по `close[t]` (`moex_volatility/scripts/s5_rerun.py:457-459`, `moex_volatility/scripts/s5s6_rerun.py:371-372`); используется σ строки t. Заглядывания вперёд нет; возможен лишний лаг в один день. Последняя дата прогноза 02.02.2026, последняя дата баров 03.02.2026.
- Исполнение в том же баре, что и сигнал, — свойство исходного кода; правило Д2 канона (исполнение не раньше d+1) оно не выполняет. Здесь записано как факт, решение — за владельцем.

## 5. Период и комиссия

| Что | Значение | Источник |
|---|---|---|
| Тестовый период напечатанных чисел | 03.01.2022 – 30.12.2025, 1062 торговых дня (2022 — 234, 2023 — 254, 2024 — 256, 2025 — 318) | `wf_positions_{A,B,C,D}.parquet`, `STR/msp/perstrat_daily_returns/S5_A_inst.csv`; список лет — `moex_volatility/scripts/stage5_msp.py:50` |
| Январь–февраль 2026 | в напечатанные Шарпы и описательные показатели не входит; входит только в корреляцию 0,2135 (`output_4_3`) | `moex_volatility/scripts/v4_data_43.py:26` |
| Позиции 05.01–03.02.2026 | `STR/walkforward_v4/daily_positions_2026.parquet`; для S5/S6 построены **прежним v4**, не v4_1, параметрами года 2025; подхода C для S5/S6 нет | `moex_volatility/scripts/run_v4_2026_fix.py:186-203`, `moex_volatility/scripts/run_v4_2026_fix.py:245-248` |
| Число бумаг | 17 | `moex_volatility/scripts/stage5_msp.py:46-47` |
| Годовая шкала | √252 для Шарпа; `n/252` для числа лет | `moex_volatility/scripts/stage5_msp.py:44`, `moex_volatility/scripts/stage5_msp.py:127`, `moex_volatility/scripts/stage5_msp.py:268` |
| Комиссия в метриках печати | 0,05 % на сторону (`inst`); рядом 0,06 % (`std`) | `moex_volatility/scripts/stage5_msp.py:52` |
| Комиссия при отборе параметров | 0,40 % на сторону | `moex_volatility/scripts/strategies_walkforward_v4.py:115` |
| Комиссия в файле позиций | нет: `daily_gross_return` валовая | `moex_volatility/scripts/strategies_walkforward_v4_1.py:1441-1442` |
| Ставка на свободный капитал | ключевая ставка / 365 × календарные дни × (1 − экспозиция); в Шарпе вычитается ставка / 365 × календарные дни | `moex_volatility/scripts/stage5_msp.py:213-233` |
| Файл ставки | `/Users/nilysenok/Desktop/PhD/results/final/strategies/pairs/data/cbr_key_rate.parquet` — на Маке отсутствует; без него код молча берёт 16 % | `moex_volatility/scripts/stage5_msp.py:42`, `moex_volatility/scripts/stage5_msp.py:66-73` |

Следствия для воспроизведения.
- 2025 год содержит 318 торговых дней (у SBER 65 баров приходятся на субботу и воскресенье), всего 1062 дня за четыре календарных года. Деление на 252 даёт 4,21 «года»: доходность и сделки в год в печати занижены относительно календарных примерно на 5 %, Шарп масштабируется √252 при фактических 265 днях в году.
- Ставку, по которой считалась печать, можно восстановить из сохранённых рядов: `rf = (total_ret − excess_ret)/cal_days·365` по `STR/msp/perstrat_daily_returns/S5_A_inst.csv`. Ряд ступенчатый, значения от 0,075 до 0,21.
- В уровне 1 (описательные показатели) ставки нет вообще.

## 6. Открытые вопросы

1. **Генератор `wf_positions_B.parquet` не найден.** Известно только свойство: A × множитель, общий для стратегий, обратно связанный с σ_h5 (раздел 1.2). Без него подход B печати (S5 1,23; S6 2,03) исходным кодом не воспроизвести; можно воспроизвести только из сохранённого файла. Умолчание для L2 и L3: B считать из сохранённого файла, B из v4_1 показывать отдельной строкой.
2. **Схема весов у S5.** A, C, D напечатаны по лучшей схеме (`best_weight`), B — по равным весам, хотя лучшая у B даёт 1,288. Это правило таблицы или опечатка — по репозиторию не установить. Для сравнения при равных весах: 1,217 / 1,230 / 1,182 / 1,221.
3. **Период.** Ориентир владельца — «2022 — февраль 2026», файлы печати — до 30.12.2025. Позиции января–февраля 2026 для S5/S6 построены другим кодом (v4) и без подхода C. Нужен ли пересчёт на 2026 год кодом v4_1 — вопрос этапа после L3.
4. **Какая корреляция напечатана:** 0,2135 (2022 – 03.02.2026, `output_4_3`) или 0,214 (2022–2025, `strategy_returns_daily.csv`). Обе дают 0,21.
5. **Таблицы 2.16, 2.17, 2.18–2.25 диссертации** в репозитории отсутствуют; сверка сеток с текстом не выполнена. Нужен файл диссертации.
6. **Выбранные точки по бумагам и годам** (10 конфигураций A, точки C и D) не сохранены. Получить их можно только повторным прогоном (L3) — тогда же проверяется, что `v4_horizon_selections.csv` соответствует позициям печати.
7. **Перекладка** `daily_positions.parquet` → `wf_positions_{A,C,D}.parquet` в репозитории не найдена (результат проверен побитово, скрипт неизвестен).
8. **Файл ключевой ставки** отсутствует; ряд восстановим из сохранённых доходностей (раздел 5). По `docs/fastbt_spec.md` п. 9 этот ряд расходится с рядом ЦБ на 227 дней — в этом листе не перепроверялось.
9. **Построение `hybrid_adaptive_h*_annual.parquet`** (обучение, окно, что известно на дату) в этом листе не разбиралось; выравнивание проверено только по корреляциям на одной бумаге (SBER, h1).
10. **Файл `docs/plany/Все_целевые_значения_главы3-4_с2026.md`** отсутствует (Д-002); ориентиры взяты из блока владельца.

## Хэши файлов, названных выше

| Файл | SHA-256 |
|---|---|
| `STR/walkforward/wf_positions_A.parquet` | `36f713d2cd33f8776b2a6f4f07099acaf39d8ad83226ceeddf3f5436fa6203e6` |
| `STR/walkforward/wf_positions_B.parquet` | `b10c27096a1ca31d53d0d359493755e524d7b63323bc6a163f8d34751d6f0e5c` |
| `STR/walkforward/wf_positions_C.parquet` | `fb7a0354ef7894fa0b893e2bca8da85990147ed6ac0012554eb19daa41b8dd37` |
| `STR/walkforward/wf_positions_D.parquet` | `a551fc79671de96336f6a7f4ed88e5b53e9740943c86269a6f7d7bdff3072825` |
| `STR/walkforward_v4/daily_positions_pre2026.parquet` | `dd5ba5e22e36cf135664b72fc8a450d15c0f00eb211f8618174a7b9fddceeb2a` |
| `STR/walkforward_v4/daily_positions.parquet` | `beb42a8ab249c78d70d23d3d1030808e146aa2715c8dbd833c28c981a159ccfa` |
| `STR/walkforward_v4/daily_positions_2026.parquet` | `2460fee05e99499e6d7d82599b763e7ecdb6a67c2c7a591580ad71102fbf585d` |
| `STR/msp/msp_results.csv` | `714aeeb313278fdbe8c6b61587ee1706afa25f50d25544a6e8aec638ca4b3111` |
| `STR/msp/perstrat_results.csv` | `41d3b1c5eef5a671e20684f188be76eb4575b0fdeb50272a135797a6b0a8cd12` |
| `STR/descriptive/per_ticker_stats.csv` | `966e76cfecc4c992122c8008c77e84b52a02954ffebbbc60eaa76eccfe510c3a` |
| `moex_volatility/output_4_3/table_2_correlation_matrix.csv` | `63be540837d593f7386bb3ece08e32d6da87e48aa5535388233c185f84cbdbd9` |
| `STR/walkforward_v4/tables/strategy_returns_daily.csv` | `7ce55c8f8acee96a93b5479ccd44a7c18f834ba20a15f5c5dbf26965843ec523` |

Код: коммит c22a4b3 (`c22a4b367ebb35a55b2a21cbb014f5deb90e2dc7`, 23.02.2026). `strategies_walkforward_v4_1.py`, `strategies_walkforward_v4.py` в рабочей копии отличаются от c22a4b3 только строками часового таймфрейма (кортеж уровней pivot), номера строк те же; `s5_rerun.py`, `s5s6_rerun.py`, `prepare_strategy_data_v2.py` не менялись; `strategies_walkforward.py` изменён (+374/−90), поэтому ссылки на него даны по версии коммита.

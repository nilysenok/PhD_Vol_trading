# INVENTAR S3 Donchian / S4 Supertrend (Л1, этап 1)

Пути — от корня копии `PhD_Vol_trading_gl3v_trend`. Счёта стратегий не было; сравнивались только числа в готовых таблицах, число строк до/после обрезки `date <= 2026-02-27` и столбцы. Значения после 27.02.2026 не читались и не печатались.
Проверка: `python3 scripts/trend/inventar_check.py` (пути и sha из таблицы «Реестр файлов» в конце).

## 0. Главный результат: цепочка одна — позиции V4 → `stage5c` → напечатанный Шарп (исправлено в Л7а)

Раньше здесь было «два конвейера, напечатанное — из старого». Это неверно (проверка П2 и пересчёт Л7а). Сверка `walkforward/wf_positions_{A,B,C,D}.parquet` (S3, S4, 2022-01-03 … 2025-12-30, ≤ 2026-02-27) с `walkforward_v4/daily_positions.parquet` (tf = daily) по ключу (дата, бумага, стратегия), доля строк с равными `position` и `daily_gross_return`:

| подход | строк | позиция равна V4 | доход gross равен V4 |
|---|---|---|---|
| A | 36 042 | 100 % | 100 % |
| B | 36 042 | 58,1 % | 58,4 % |
| C | 34 814 | 100 % | 100 % |
| D | 36 042 | 100 % | 100 % |

Сохранённые A, C, D 2022–2025 — побитно позиции V4; отличается только B (его источник — `SHARPE_PECH.md`, п. 4: ❓ не найден). Цепочка:

1. Позиции V4 — `moex_volatility/scripts/strategies_walkforward_v4.py` (+ `strategies_walkforward.py`) → `walkforward_v4/daily_positions.parquet` (2020-01-03 … 2026-02-03; параметры подбираются при комиссии `COMM_DAILY = 0.0040`, `strategies_walkforward_v4.py:115, 475`; 2026 — `run_v4_2026_fix.py`).
2. `walkforward/wf_positions_{A,C,D}` — те же позиции 2022–2025 (B — другой объект); их читает `stage5c_extended_portfolio.py`.
3. `stage5c_extended_portfolio.py` (комиссия 0,0005 / 0,0006: `COMM_DAILY` в `stage5c:62`; «Шарп избыточный» — `SHARPE_PECH.md`, п. 2; ставка — файл вне репозитория, `KR_PATH` строка 50, не найден) → `msp/extended_perstrat.csv` → напечатанные Шарпы: 2022–2025 (`OOS_YEARS`, `stage5c:58`; годы внутривыборочные: год Y входит в отбор параметров A, `A_SPRAV.md` §1). (Уточнено 04.12.2026, Т-002) было: «ставка — файл вне репозитория, не найден»; стало: ряд ставки диссертации восстановлен из сохранённых дневных рядов (`A_ITOG.md`, раздел 2), исходный файл `cbr_key_rate.parquet` по-прежнему не получен.

«Старый конвейер stage3» (`stage3_walkforward.py`, `stage3b_reoptimize_b.py`, `stage3c_bcd_30phases.py`) напечатанного не давал: числа считает `stage5c` по сохранённым позициям, а позиции A, C, D побитно равны V4. Что именно записало сохранённые `wf_positions_{A,C,D}` (V4 или stage3 с тем же результатом), по коду не установлено ❓; повтор `stage3c` (B.01–B.10) сохранённый B не воспроизвёл (`SHARPE_PECH.md`, п. 4). Другой цепочки, дающей напечатанные числа, не найдено.

Следствие: ориентир «2022 — февраль 2026» в `_obshchee.md` расходится с кодом печатных таблиц: `wf_positions_*` и `extended_perstrat.csv` заканчиваются 2025-12-30; строки 2026 есть только в `daily_positions` V4.

## 1. Напечатанные 0,62 / 0,65 / 1,36 / 1,81 и 0,92 / 1,01 / 1,62 / 1,96 — откуда (пункт в)

1. Эти Шарпы — лучший вариант на 2022–2025 (`stage5c_extended_portfolio.py:505–510`) — потолок; годы внутривыборочные: год Y входит в отбор параметров, см. `A_SPRAV.md` §1 (уточнено 04.12.2026, Т-002; было: «по тесту 2022–2025»). Жёстко вписаны (литералы) в скрипты: `moex_volatility/scripts/fig_4_5_to_4_9.py:51–54` (рис. 4.5, столбцы S1…S6, подпись «Шарп») и `moex_volatility/scripts/create_presentation_v8.py:406–407` (слайд 10, `data10`). Больше нигде в коде: поиск по `.py/.csv/.md/.txt/.json/.docx` (без `models*`) по набору из 4 чисел вернул эти два скрипта, `FINAL_RESULTS.md`, `STATUS.md` и результаты старых прогонов (`walkforward*/data/*.csv`) — в последних числа случайные по совпадению значений.
2. Числовой источник — столбец `sharpe_excess`, `comm_label=inst` (0,0005), строка `best_variant=True` в `moex_volatility/results/final/strategies/msp/extended_perstrat.csv`; пишет `stage5c_extended_portfolio.py` (Часть 1: выбор × веса × подход, 720 вариантов). Шарпы ниже — **лучший вариант на 2022–2025 (внутривыборочные: год Y входит в отбор, `A_SPRAV.md` §1; было: «по тесту», уточнено 04.12.2026, Т-002)** (`idxmax` по `sharpe_trading`, `stage5c_extended_portfolio.py:505–510`) — **потолок**, не оценка вне выборки. Сверка (из файла):

| | A | B | C | D |
|---|---|---|---|---|
| S3 | POSITIVE/EW 0,622 | POSITIVE/EW 0,652 | ALL/EW 1,356 | ALL/IV 1,812 |
| S4 | ALL/IV 0,921 | ALL/IV 1,006 | ALL/EW 1,616 | ALL/EW 1,961 |

Все 8 чисел совпадают с напечатанными после округления до сотых.
3. Что это за число: Шарп избыточный равновзвешенного/взвешенного **портфеля** 17 бумаг (не среднее по бумагам), с выбором варианта (набор бумаг ALL/POSITIVE/TOP12 × схема весов) внутри каждой ячейки (стратегия, подход). Выбор — `stage5c:506–510`: `idxmax` по `sharpe_trading` **на тех же строках** (2022–2025 — внутривыборочные: год Y входит в отбор параметров, `A_SPRAV.md` §1), т. е. выбор на тех же данных, по которым оценивается, число — потолок (уточнено 04.12.2026, Т-002; было: «на тех же OOS-строках … выбор на тесте»). Пороги выбора набора бумаг и весов — по обучению (`ticker_train_sharpe`, walk-forward по годам), сам выбор «лучшего из 720» — по тем же внутривыборочным годам 2022–2025 (было: «по тесту»; уточнено 04.12.2026, Т-002).
4. Без выбора варианта (`perstrat_results.csv`, EW/ИV): S3 A 0,593, B 0,621, C 1,357/1,466, D 1,311/1,812; S4 A 0,882/0,922, B 0,958/1,006. То есть 0,62 у S3 A — это 0,622 при POSITIVE/EW, а не 0,593 при ALL/EW.
5. В `docs/` и `moex_volatility/results/final/strategies/chapter4_tables.docx` (sha ниже) таблиц с номерами 2.14, 2.15, 2.18–2.25 по запросу «Таблица 2.xx» не найдено: искал `docs/dissertaciya/`, `docs/tekst_chernoviki/`, `moex_volatility/dissertation_materials/`, `~/Developer/PhD_Vol_trading/docs/`, `~/Developer/общее`. Номерация 2.xx относится к главе 2 (прогнозы); сверка сеток с этими номерами — ❓ (текста главы 4 с такими номерами в доступных копиях нет). Сверка сетки сделана с `FINAL_GRIDS.txt` и кодом.

Другие напечатанные ориентиры (доходность 16,4 %, экспозиция 50,7 %, сделок/год 4,0, просадка −34,9 %, доля прибыльных 51,6 % для S3 A; 14,8 / 31,6 / 2,8 / −28,0 / 52,2 для S4 A; корреляция 0,86) — (уточнено 04.12.2026, Т-002) было: «❓ точный генератор не найден»; стало: генератор шести показателей — `compute_per_ticker_stats` (`moex_volatility/scripts/stage5_msp.py:104-170`; 3,97 сделок/год и 51,57 % доли прибыльных дней у S3 A против напечатанных 4,0 / 51,6, `A_ITOG.md`, разделы 1 и 3), корреляции — `v4_data_43.py:108-143`; прежнее: в `extended_perstrat.csv` S3 A ALL/EW: экспозиция 50,6, ann_ret 23,19 (лог-сумма/год, не 16,4 %). Кандидаты `v4_final_tables_42.py`, `unified_sharpe.py`, `calc_final_comparison.py` (`moex_volatility/scripts/`), `output_4_2_final/`, `section_4_2_all_data.md` читают конвейер V4 (`daily_positions.parquet`), проверка соответствия — задача Л2.

## 2. Код S3 и S4 (сигнал → исполнение)

Конвейер V4 и «stage» используют общие функции `strategies_walkforward.py`:
- **S3 Donchian сигнал**: `strategies_walkforward.py:732–753`, `gen_s3_signals`: `hc = max(high, w)`, `lc = min(low, w)` сдвинуты на 1 день (`prev_hc`, `prev_lc`, т. е. канал без текущего бара); вход long: `close > prev_hc` и `ADX14 > 20` и `объём/SMA20(объём) > 1` и `vf_pass`; short симметрично по `close < prev_lc`; выход long — `close < prev_lc`, выход short — `close > prev_hc`; `sig[:WARMUP=200] = 0`. Кэш — `precompute_donchian_cache`, строка 406 (`rolling(w).max()/min()`).
- **S4 Supertrend сигнал**: строки 755–773, `gen_s4_signals`: пересечение `close` и линии SuperTrend (`calc_supertrend(high, low, close, atr_period, multiplier)`, строки 414–419) со сдвигом на предыдущий бар, плюс `ADX14 > 20` и `vf_pass`; выход — обратное пересечение. Сетка: `SIGNAL_GRIDS["S3"] = dc_window [5,10,15,20,25,30,40,50,60]`, `["S4"] = atr_period [7,10,14,20,25,30] × multiplier [1.5,2,2.5,3,3.5,4]` (строки 81–82).
- **Исполнение**: `bt_trend_v3` (`strategies_walkforward.py:1014`), `dispatch_bt_atr_v3` (строка 1930): вход по **закрытию бара сигнала** (`ep = close[t]`, `pos[t] = cp`), доход бара t — `pos[t]·log(close[t+1]/close[t])` (`log_ret[:-1] = log(close[1:]/close[:-1])`, `strategies_walkforward_v4.py:1051–1052`; в stage-конвейере то же, `stage3_walkforward.py:545`). Лага исполнения в d+1 нет (решение и исполнение по одному закрытию — вход «в закрытие сигнального дня»).
- **Сетка управления риском (тренд)**: `TREND_RM_GRID` (`strategies_walkforward.py:130–155`, 396 вариантов; V4 — `TREND_RM_GRID_V4`, `strategies_walkforward_v4.py:320–352`). Подход A выбирает точку сетки по обучению, ансамбль top-10 «голосование большинством» (`stage3` и V4: `strategies_walkforward_v4.py:627–631`).
- **Подход A V4**: `approach_a_v4`, `strategies_walkforward_v4.py:471–638`: обучение `train_mask[WARMUP:train_end]`, где `_, train_end = _year_bounds(dates, test_year)` (строка 494) — индекс 1 января года Y+1 (`_year_bounds(dates, Y)` возвращает индексы 1 января Y и 1 января Y+1, `strategies_walkforward.py:2013-2018` в этой копии, `:1753` в коммите c22a4b367), то есть **обучение для года теста Y идёт до 31 декабря Y включительно и включает сам год Y** (расширяющееся окно; исправлено в Л10, ранее здесь было «всё до 1 января года теста»; подтверждено опытом Л9, `A_SPRAV.md`), критерий — чистый Шарп с комиссией (`calc_sharpe_v4`, ddof=1, √252), фильтр `Шарп>0, MDD>−30 %, экспозиция>5 %`, фаза 1 грубая сетка → top-50 → фаза 2 соседи → top-20 → фаза 3 слой исполнения (`EXEC_GRID_DAILY`, 24 комбинации) → top-10.

## 3. Подходы B, C, D — формулы (одна строка)

Прогноз: `sigma_h{1,5,22}` из `vpred_aligned.parquet`, для бара t берётся последняя строка с датой ≤ t (`np.searchsorted(..., side="right") − 1`: `strategies_walkforward_v4.py:1095–1097`, `stage3_walkforward.py:574–578`). Строка даты d содержит прогноз, сделанный на закрытии d на день d+1 (проверка: корреляция `rv_actual_h1[d]` с `r²` дня d+1 = 0,963, с `r²` дня d = 0,103, SBER) — **лага в использовании нет, но и нет сдвига «на следующий день»: прогноз закрытия t применяется к решению на закрытии t**, что допустимо.

- **B (стопы по прогнозу σ)**, тренд (`bt_trend_vpred_v3`, `strategies_walkforward.py:1508–1605`): при входе `sl = ep·(1 ∓ k_sl·σ_t)`; стоп каждый день подтягивается `tsl = rolling_high₁₀[t] − k_trail·σ_t·close[t]` (long) и берётся `max(sl, tsl)`; выход по `low ≤ sl`, по сигналу выхода или по `held ≥ max_hold`, где `max_hold = base_hold·(σ_med/σ_вход)^γ` в `[3, 3·base_hold]`, `base_hold = 30` (дневные), `σ_med` — медиана σ по всей серии (`np.nanmedian(sigma[sigma>1e-6])`, **по всей выборке, включая тест**: `strategies_walkforward_v4.py:703–704`); безубыток при `close−ep > k_be·σ_вход·ep`. Сетка B тренда: `k_sl` {0,5…3}, `k_trail` {0,5…3}, `k_be` {None,0,5,1,1,5,2}, `γ` {None,0,5,1}, горизонт {h1,h5,h22} — 6·7·5·3·3 = 1890 (`B_GRIDS_V3["Trend"]`, строки 167–172). Выбор по Шарпу на валидации с 1 января 2021 по 31 декабря года теста Y включительно (`_, val_start = _year_bounds(dates, 2020)` — второй элемент пары, начало 2021; `_, val_end = _year_bounds(dates, test_year)` — начало Y+1; исправлено в Л10, ранее было «2020 … год перед тестом»; подробно — п. 5).
  Старый конвейер: `_apply_B_numba` (`stage3_walkforward.py:990–1075`): оверлей на позиции A, `sl = ep·(1−k_sl·σ)`, `tp = ep·(1+k_sl·ratio·σ)`, стоп по закрытию (`close <= sl`), `base_hold` {5,15,50}.
- **C (фильтр режима)**: `_build_c_mask_v3` (`strategies_walkforward.py:2222–2263`): `pctrank_t = rank_pct(σ_t в окне lookback)` (`rolling(lookback).rank(pct=True)`, `lookback` {126,252,504}); тренд: маска `pctrank > threshold` (порог {0,25…0,75}) (с гистерезисом: выход при `< threshold−0,10`); `direction` «rise»/«fall»: `σ_t − σ_{t−5} > 0` / `< 0`; `term_filter`: `σ_h22/σ_h1 > 1` для тренда; позиции A обнуляются вне маски (`a_pos[~mask] = 0`). Выбор по Шарпу на валидации с ограничением экспозиции ≥ 5 % и сделок/год ≥ 10 (запасной — 3 % и 6): `approach_c_v4`, `strategies_walkforward_v4.py:762–889`.
- **D (размер позиции)**, V4: бинарный затвор: `scale = min((target_vol/σ_sm)^γ, max_lev)`, позиция `a_pos·1[scale ≥ gate]`, `gate ∈ {0,3; 0,5; 0,7; 1,0}`, `σ_sm` = EWM(span {None,5,20}) с `vol_floor` {None,0,10} и `vol_cap` {None,0,60} (`approach_d_v4`, `strategies_walkforward_v4.py:898–979`; `_compute_d_scale_v3`, `strategies_walkforward.py:2431–2457`). Старый конвейер: непрерывное масштабирование `a_pos·clip((σ_target/σ)^γ, 0, 1)`, `σ_target` {0,05…0,30}, `vol_floor` {0,1; 0,3}, `vol_cap` {1,5; 2,0; 3,0} (`apply_D`, `stage3_walkforward.py:1373–1392`).
  **Замечание (код, не счёт; перепроверить в Л2/Л3)**: `σ` — дневная (`sigma_h1` SBER: среднее 0,0165, медиана 0,0149, мин. 0,0074, макс. 0,131 по 2351 строке), а `vol_floor` в старом конвейере 0,1 или 0,3 — выше почти всех значений σ, т. е. `σ := vol_floor` и `scale` почти константа: «D» ≈ постоянный множитель на A (<1, `scale ≤ 1`), прибавка Шарпа избыточного может идти от процента на свободный капитал `(1−|поз|)·ставка` (`calc_excess_sharpe`). Подтвердить ❓: параметры C/D по бумагам и годам в `wf_C_results.csv`/`wf_D_results.csv` не сохранены (у B есть `best_*`), `grids/stage3_wf_{C,D}_005_best_params.json` — ❓ состав не проверен.
- **C для S3/S4 в старом конвейере**: `apply_C` (`stage3_walkforward.py:1187–1262`): та же логика `pctrank`, пороги {0,25; 0,55; 0,85}, `lookback` {63,252}.

## 4. Прогнозы, которые читают B, C, D (пункт 4)

- **Файл**: `moex_volatility/results/final/strategies/data/vpred_aligned.parquet` (sha ниже), 39 934 строки, столбцы `date, ticker, sigma_h1, sigma_h5, sigma_h22`, даты 2017-01-03 … 2026-02-02; строк после 2026-02-27 — 0 (сравнение: 39 934 до обрезки, 39 934 после). 17 бумаг. NaN у SBER: h1 0, h5 4, h22 21.
- **Заглядывания вперёд в прогнозе нет (проверено П1, пересчитано в Л7а):** корреляция `sigma_h1²[d]` с `r²` дней d−1 / d / d+1 / d+2 (r — лог-доходность `close` из `ohlcv_daily_full.parquet`, ≤ 2026-02-27): SBER 0,634 / 0,401 / 0,206 / 0,222 (П1: 0,639 / 0,403 / 0,208 / 0,224); LKOH 0,676 / 0,414 / 0,321 / 0,257 (П1: 0,678 / 0,412 / 0,320 / 0,256). Максимум на d−1, то есть прогноз строки d опирается на данные не позже d−1; расхождения с П1 в третьем знаке — способ расчёта доходности, вывод тот же.
- **Модель**: `sigma = sqrt(clip(pred_V1_Adaptive, 0))`, где `pred_V1_Adaptive` — столбец `walkforward_all_h{1,5,22}.parquet` (`prepare_strategy_data_v2.py:116–137`), колонка «V1 Adaptive» (адаптивный гибрид; рядом в тех же файлах `pred_HAR-J, pred_XGBoost, pred_LightGBM`). **Состав «V1 Adaptive»** (`moex_volatility/scripts/walk_forward_adaptive.py:262–330`, `train_hybrid_adaptive`): HAR-J + лучшая из XGBoost / LightGBM по QLIKE валидационного (прошлого) года; вес HAR-J подбирается сеткой 0…0,60 с шагом 0,01 по QLIKE прошлого года, обрезка веса в [0,05; 0,55]; резерв — обратные QLIKE (`inverse_qlike`), без года валидации — вес 0,20. Прогноз 2026 — `walk_forward_extend_2026.py:351` (та же схема, валидация — 2025). Проверка: `sigma² = rv_pred` из `predictions_aligned.parquet` с расхождением 3,5·10⁻¹⁸. ❓ Это не «гибрид V4–V7 диссертации (harj/hybrid_v7)» из `docs/otchety/`: источник `results/final/data/predictions_walkforward/walkforward_all_h*.parquet` (обученные до 2022, годовое переобучение — ❓ не проверено). Файл `vpred_aligned_harj.parquet` — другой sha (HAR-J вариант); какая версия использовалась в напечатанном — ❓: оба кода читают `vpred_aligned.parquet`.
- **Горизонт**: не один. В B, C, D каждый горизонт — параметр сетки (h1, h5, h22), выбирается по Шарпу валидации для каждой бумаги и года (`bp["horizon"]`, `cp["horizon"]`, `dp["horizon"]`). Таблица выбора V4: `walkforward_v4/tables/v4_horizon_selections.csv` (скрипт `v4_extract_horizons.py`), число выборов за 2022–2025 по 17 бумагам (h1/h5/h22): S3 B 34/18/16, S3 C 33/14/20, S3 D 26/25/17; S4 B 32/21/15, S4 C 37/13/14, S4 D 30/24/14. Для C дополнительно всегда используются σ_h22 и σ_h1 (term_filter). Для старого конвейера: B — `best_horizon` в `wf_B_results.csv`; для C/D — ❓.
- Все прогнозы σ в расчёте используют метку-бар даты t для бара t; сам прогноз сделан на закрытии t (см. п. 3).

## 5. Параметры по бумагам и годам (пункт 3)

- Правило выбора: расширяющееся окно; **A: обучение для года теста Y — по 31 декабря Y включительно, т. е. включает год Y** (`train_mask[WARMUP:train_end]`, `WARMUP=200`, `_, train_end = _year_bounds(dates, test_year)` — индекс 1 января Y+1, строки 494, 503; исправлено в Л10, ранее здесь было «всё до 1 января года теста»; см. `A_SPRAV.md`), тест — год `test_year ∈ {2022, 2023, 2024, 2025}` (V4: A ещё 2020–2021 и 2026; B/C/D `BCD_TEST_YEARS = 2022…2026`). **B/C/D (по чтению кода, без счёта): окно валидации `val_mask[val_start:val_end]`, где `_, val_start = _year_bounds(dates, 2020)` — индекс 1 января 2021, а `_, val_end = _year_bounds(dates, test_year)` — индекс 1 января Y+1, т. е. окно с 1 января 2021 по 31 декабря Y включительно и тоже включает год Y** (`approach_b_v4` 661–669, `approach_c_v4` 840–848, `approach_d_v4` 907–915); ранее здесь было «2020 … 31 декабря предыдущего года» — неверно с обоих концов. Критерий — Шарп с комиссией на обучении; комиссия отбора A — 0,40 % за сторону (`strategies_walkforward_v4.py:115`).
- 2026 (январь–февраль): позиции из `run_v4_2026_fix.py`: пересчёт с `test_year=2025` и вырезка строк 2026 (`daily_positions_2026.parquet`, 91 854 строки, 2026-01-05 … 2026-02-03). Подбор для 2026 отдельно не делался: действуют параметры, выбранные для 2025 (обучение до 1.01.2026 не пересчитывалось). (Уточнено 04.12.2026, Т-002) было: «❓ позиции 2026 по коду должны быть нулевыми при `A_TEST_YEARS = [2025]`» — неверно; стало: в `approach_a_v4` (`strategies_walkforward_v4.py:492-498`) для `test_year=2025` `test_end` — это `_, test_end = _year_bounds(dates, 2026)`, то есть конец данных (2026 включён), поэтому позиции 2026 ненулевые (`run_v4_2026_fix.py`; экспозиция 05.01–03.02.2026 — 32,2 % (S3) и 17,4 % (S4), `A_ITOG.md`, раздел 1).
- Где лежат: A — `walkforward_v4/daily_positions.parquet` (позиции), `walkforward_v4/trade_log.parquet`; параметры по бумаге/году для старого конвейера — `grids/stage3_wf_{A,B,C,D}_005_best_params.json` (ключ `S3_SBER_2025` и т. п.; у A там только метрики обучения, ❓ сами параметры сигнала по бумаге/году не нашёл); B — `best_k_sl, best_ratio, best_base_hold, best_hold_gamma, best_be_trigger, best_horizon` в `walkforward/wf_B_results.csv`. Для V4 параметры сигнала/RM по годам в сохранённых файлах — ❓ (в `process_ticker_v4` хранятся только в памяти, `params_by_year`), сохранён лишь горизонт.

## 6. Сетки (пункт 2) и сверка с таблицами

- `FINAL_GRIDS.txt` (строки 43–60): S3 — 9 сигналов × 396 RM = 3 564; S4 — 36 × 396 = 14 256 на бумагу; сверено с кодом `SIGNAL_GRIDS` и `TREND_RM_GRID`: совпадает. V4-сетка RM иная (`TREND_RM_GRID_V4`, добавлены `trail_n/trail_atr_mult` и «OFF max_hold»), число — по коду, ❓ вне `FINAL_GRIDS.txt`.
- `final_grid.json`, `narrowed_grid.json`, `narrowed_grid_v2.json`, `grid_scan_*` в `walkforward_v4/`: другой поиск (MA hull/dema/sma, пороги, подтверждения, ADX/ATR-фильтры: S1, S2, …), к S3/S4 текущего кода не относятся; ❓ используются ли — не нашёл вызова в `strategies_walkforward_v4.py`.
- Сетки B/C/D для вышеуказанных подходов: `B_GRIDS_V3`, `C_*`, `D_*` в `strategies_walkforward.py:160–203`; в `stage3_walkforward.py:94–102` — грубые `B_GRID, C_GRID, D_GRID`.
- Сверка с таблицами 2.14, 2.15, 2.18–2.25: ❓ тексты таблиц не найдены (см. п. 1.5); `chapter4_tables.docx` не содержит номеров 2.xx (искал «Таблица 2», «Шарп»; нашёл числа 1,81 в нескольких ячейках без привязки).

## 7. Сырые дневные данные (пункт 6)

- `data/ohlcv_daily_full.parquet`: 50 906 строк, `ticker,date,open,high,low,close,volume`, 2014-06-09 … 2026-02-03, строк после 2026-02-27: 0 (до/после обрезки 50 906 / 50 906). `data/ohlcv_daily.parquet`: 31 349, 2019-01-03 … 2026-02-03, после границы 0. Читаются обоими конвейерами (`load_data()`, `strategies_walkforward.py:3159–3170`; старый — `stage3_walkforward.py`). Источник — 10-мин свечи `moex_discovery/data/raw/candles_10m` (`prepare_strategy_data_v2.py:30`, путь `/Users/nilysenok/Desktop/MOEX_ISS/...` вне репозитория, ❓).
- Позиции V4 (`daily_positions.parquet`): 4 905 677 строк, 2020-01-03 … 2026-02-03, после границы 0; старые `wf_positions_{A,B,C,D}`: 108 126 / 108 126 / 106 898 / 108 126 строк, 2022-01-03 … 2025-12-30.

## 8. Найденные расхождения и вопросы (кратко)

1. Источник напечатанного — `stage5c_extended_portfolio.py` на `wf_positions`, которые для A, C, D побитно равны позициям V4 (п. 0); период 2022–2025, а не «до февраля 2026».
2. Напечатанное — Шарп **портфеля** с выбором лучшего из 720 вариантов по тем же внутривыборочным годам 2022–2025 (потолок; было: «по тесту», уточнено 04.12.2026, Т-002), а не метрика по бумаге.
3. D в старом конвейере почти константа из-за `vol_floor` (≥ 0,1 при σ ≈ 0,017) — гипотеза по коду; проверить.
4. Комиссия отбора A: `COMM_DAILY = 0.0040` (`strategies_walkforward_v4.py:115, 475`) — параметры подбираются при 0,40 % за сторону, итог (`stage5c`) считается при 0,05 % (подтверждено П1).
5. Ряд ❓: параметры C/D по годам, параметры сигнала A по бумагам, номера таблиц 2.xx, ключевая ставка ЦБ (внешний файл), HAR-J-версия прогноза.

## Реестр файлов (путь и sha256; проверяет `scripts/trend/inventar_check.py`)

| путь | sha256 |
|---|---|
| `moex_volatility/scripts/strategies_walkforward_v4.py` | dd658092587e0681a223a7ad570c7876dd8a25cdc07325d91001b0d78e7ed047 |
| `moex_volatility/scripts/strategies_walkforward.py` | 4c238a40b0ad9ffb6bf4a86416f0f058f593de8b6482721337fd351918222485 |
| `moex_volatility/scripts/run_v4_2026_fix.py` | 2d4d798ecab552ab6905232f9a22b631ac98956cadd85d193013d7bdd62cdb5c |
| `moex_volatility/scripts/stage3_walkforward.py` | aae34f94cb2a1cd9493898aa40e0b052ad87b9b3eaa4e162fc96d4cae4eb5ec7 |
| `moex_volatility/scripts/stage3b_reoptimize_b.py` | 5242730dc6e4ccf180122a0ff7002c20fffc73dddc32183a41d29d06267d13a1 |
| `moex_volatility/scripts/stage3c_bcd_30phases.py` | 82059c154da6bf458fa4b8714dce9e46fa12680f8473f0ea07a4f73941aa6a39 |
| `moex_volatility/scripts/stage5c_extended_portfolio.py` | 7e0e37361819011cc078961bbc479719f2efbf28017d59bedd45d11008c50b27 |
| `moex_volatility/scripts/stage5b_perstrat_portfolio.py` | 3aeeb74b7266b7a9a5cbfa0a099d5700ed9527f21199feb5d851d7eda1ac9888 |
| `moex_volatility/scripts/fig_4_5_to_4_9.py` | 39c1974da30fefbd557354a4f37139aee9d6f1b7adc397d4d17e21187f4c3210 |
| `moex_volatility/scripts/create_presentation_v8.py` | 0f59b8066e9d400430787d85c6e0fd24fb5dae0f5da62bb6ca0fe06098e2cfcf |
| `moex_volatility/scripts/prepare_strategy_data_v2.py` | e8e791980fea938569e5c989d4764ee73b614357940842c6460755ab42d9193b |
| `moex_volatility/scripts/v4_extract_horizons.py` | 593371e8de5ccd1d322ae8fcf51fa59bdf4e6150bacac5dfa5fa21847653131e |
| `moex_volatility/results/final/strategies/msp/extended_perstrat.csv` | 6c6cb77e00b0718109cab33b57d43a426d99daef7e9abf34c6aa35506e61cad3 |
| `moex_volatility/results/final/strategies/msp/perstrat_results.csv` | 41d3b1c5eef5a671e20684f188be76eb4575b0fdeb50272a135797a6b0a8cd12 |
| `moex_volatility/results/final/strategies/msp/bcd_extended_perstrat.csv` | 7dfef07e304b227cf6f5afe525ae16cfc5b585b96807f7d737e5f91adea8564e |
| `moex_volatility/results/final/strategies/walkforward/wf_positions_A.parquet` | 36f713d2cd33f8776b2a6f4f07099acaf39d8ad83226ceeddf3f5436fa6203e6 |
| `moex_volatility/results/final/strategies/walkforward/wf_positions_B.parquet` | b10c27096a1ca31d53d0d359493755e524d7b63323bc6a163f8d34751d6f0e5c |
| `moex_volatility/results/final/strategies/walkforward/wf_positions_C.parquet` | fb7a0354ef7894fa0b893e2bca8da85990147ed6ac0012554eb19daa41b8dd37 |
| `moex_volatility/results/final/strategies/walkforward/wf_positions_D.parquet` | a551fc79671de96336f6a7f4ed88e5b53e9740943c86269a6f7d7bdff3072825 |
| `moex_volatility/results/final/strategies/walkforward/wf_A_results.csv` | 6cbc1d0a9b2eed0ccfbf105d5bbe4746846f1ac53de2f6930445d4605023ac36 |
| `moex_volatility/results/final/strategies/walkforward/wf_B_results.csv` | 2f3409febeea9750b326b413b6febfab35fa43eb73ff6550cf1de43026288166 |
| `moex_volatility/results/final/strategies/walkforward/wf_C_results.csv` | bb84b250bbb5221964b58d52e42862cd733e5c57f40644772ae923d6745c3c85 |
| `moex_volatility/results/final/strategies/walkforward/wf_D_results.csv` | 410481dbfdd0e84eb218cf2f9f2b08bf4a4e45f1197e5100788893d4a302fd8d |
| `moex_volatility/results/final/strategies/walkforward_v4/daily_positions.parquet` | beb42a8ab249c78d70d23d3d1030808e146aa2715c8dbd833c28c981a159ccfa |
| `moex_volatility/results/final/strategies/walkforward_v4/daily_positions_2026.parquet` | 2460fee05e99499e6d7d82599b763e7ecdb6a67c2c7a591580ad71102fbf585d |
| `moex_volatility/results/final/strategies/walkforward_v4/trade_log.parquet` | af6b972c4b54ae1dc16020fa2fcbd745244120bf3c6c3ba0c1e988325347c7f3 |
| `moex_volatility/results/final/strategies/walkforward_v4/final_grid.json` | f442706ac063158bc084cd130337292e51a9d6abe4f1077b6f653d0292d90481 |
| `moex_volatility/results/final/strategies/walkforward_v4/narrowed_grid.json` | a1a2c9c71147e62b56e785788b58de55deb4f1358b18ab35a54cb1317ee6074d |
| `moex_volatility/results/final/strategies/walkforward_v4/narrowed_grid_v2.json` | c6f237e60da8211cb2b63fc7ed7dc1ef103bf814e165f8ab03b1b0fd0b3939d1 |
| `moex_volatility/results/final/strategies/FINAL_GRIDS.txt` | 71dc72d20af7eb640662b07ffceecaee72432f471940f732a330d1afb44de1ab |
| `moex_volatility/results/final/strategies/walkforward_v4/tables/v4_horizon_selections.csv` | 9366964d2cc2691e8e82f9a739d767da8504a1d11ef8ca549e78bbdd5d7d1794 |
| `moex_volatility/results/final/strategies/walkforward_v4/tables/v4_summary_sharpe.csv` | 59789b23705311bf46f1d92350d9e6c170647b16d38a5b2b30096c3b36f6a491 |
| `moex_volatility/results/final/strategies/walkforward_v4/data/wf_v4_all_results.csv` | 4a057e9122ec28eb8a838a79e9ad7fcfdaf92933da04d40c8f4927163e18f762 |
| `moex_volatility/results/final/strategies/grids/stage3_wf_A_005_best_params.json` | 4a83ac5571d4bbae1fc1e44e740074ec4ff44034b9ccf0ac39fa77b303638cbb |
| `moex_volatility/results/final/strategies/grids/stage3_wf_B_005_best_params.json` | 20a6cabce86fa1003109c6a29397bb90237546a832fac29e5a06b2aa78d20f76 |
| `moex_volatility/results/final/strategies/grids/stage3_wf_C_005_best_params.json` | 34d4d94e8f562954f16106e12aa1bf3be8c6f5c8a7fb66de703dd732e799327a |
| `moex_volatility/results/final/strategies/grids/stage3_wf_D_005_best_params.json` | e074c31ebc53070cdc6092f38fe1348e8e8b26c142c6753464472f66dddc7d8f |
| `moex_volatility/results/final/strategies/data/vpred_aligned.parquet` | 8906a88bd9c1f9e38f0c40af0310fa7bcee54903679a91df62544b222def0e1d |
| `moex_volatility/results/final/strategies/data/vpred_aligned_harj.parquet` | 3b4e5525055f17b3478e5a277f9ade1f71ad7da685bfe90fa55a8c85f0c4f2bc |
| `moex_volatility/results/final/strategies/data/predictions_aligned.parquet` | 9e738c36489ffd1df13fcdb1a6e636ec39a5bdc4cd7ef9721632702ee32b9451 |
| `moex_volatility/results/final/strategies/data/ohlcv_daily_full.parquet` | 5453fb8f15b96ffbf7ecb4944db659161f29caef521fb15263a474e9168ca400 |
| `moex_volatility/results/final/strategies/data/ohlcv_daily.parquet` | 039b69bdac643772adfc85583c825a65a99d4703cc4d1ad2bcf0df649c8122df |
| `moex_volatility/results/final/strategies/chapter4_tables.docx` | bcfff85e5845b47a2a589d8d6775ccd097901d98d638614adead4a848af36560 |
| `moex_volatility/results/final/data/predictions_walkforward/walkforward_all_h1.parquet` | 3288bb9fe10a8dc77627ad0c720587bcc9b485fb6eec77568c1b93b15e900dfe |
| `moex_volatility/results/final/data/predictions_walkforward/walkforward_all_h5.parquet` | 5dfa9cbf66896ee7ea3e8b65d6fb67dc1f0ffd4d55da15b431deefbf6710c507 |
| `moex_volatility/results/final/data/predictions_walkforward/walkforward_all_h22.parquet` | 1c338564df8c2fdc87000d4b5785e6bb8385e804e3f2f7c1309a785dc997a4cf |
| `moex_volatility/FINAL_RESULTS.md` | d2f217dd6f55ced2fddfe7730c7f15d3435fa3adbebbf7e1a2519b6e2f9cf760 |
| `moex_volatility/scripts/walk_forward_adaptive.py` | 99836cb86a4f06ec2bdc6d405846888e04385557fad7efbe6dd87a24dd2bcc2f |
| `moex_volatility/scripts/walk_forward_extend_2026.py` | 9e003608d8938488e3b0f7252cfbd4b6ef949277061c1a1f147ae0116b5c5590 |

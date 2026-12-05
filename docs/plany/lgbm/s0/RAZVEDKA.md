# RAZVEDKA — В15-S0: что такое S0, откуда 0,8444, из чего 234 признака (kodir, 05.12.2026)

Только dev (t⁺ ≤ 31.12.2021); числа full — только цитаты из закрытых отчётов с путём, свой счёт на full не делался. Все числа dev перемерены в этом листе (команды — внизу).

## 1. Где S0 и как он устроен
- **S0** — «исходная модель диссертации»: LightGBM, `boosting_type = dart`, один зерно (42), настройки из `moex_volatility/models/lightgbm/params_h{h}.json` (печатные, не подбирались здесь): h1 — 784 дерева, 33 листа, глубина 6, lr 0,1056; **h5 — 634 дерева × 44 листа**, глубина 8, lr 0,1181; **h22 — 1471 дерево × 182 листа**, глубина 15, lr 0,0339 (в задании «634 × 44» — это h5, а не h22). Цель — ln RV(t+h) (точечная RV дня t+h), потеря L2, без калибровки.
- Вход — 234 признака `moex_volatility/data/prepared/config.json` → `feature_cols`; матрица `moex_volatility/data/features/features_all.parquet`, пропуски — медиана строк ≤ 2017-12-31 (как `00_prepare_data.py`), затем NaN/inf → 0.
- Шаги печатного прогона — «D-деление» walk-forward по годам: модель года Y учится на годах < Y−1; год Y−1 — блок ранней остановки (у dart ранняя остановка не работает — блок ничего не меняет); тест — год Y.
- Код в этой копии: `models_v2/gl3v/t3/core.py` (`prepare`, `fit_step`, `run_config`), `t3/run_s01.py`; сохранённый ряд воспроизведения — `data/regen/gl3v/T3/T3.S0.h{1,5,22}.s42.parquet`.
- Печатный ряд h22 — `moex_volatility/data/predictions/walk_forward/lightgbm_h22_annual.parquet` (столбцы date, ticker, year, rv_actual, rv_pred; date — день прогноза d).

## 2. Откуда 0,8444
- Горизонт **h22**; ряд — печатный `lightgbm_h22_annual.parquet` (S0, dart, 1 зерно); усреднение — **по бумагам (М17)**: QLIKE каждой бумаги за все строки 2017–2025, затем среднее по 17 бумагам. Файлы: `docs/otchety/gl3v/T3/C3/C3_FULL.md`, `docs/plany/lgbm/itog/ITOG.md` (разд. 1 и 7: 0,844387 по бумагам; «по годам» тот же ряд даёт 0,8700 / 0,8702 — это печатные 0,870). 0,928 — другой ряд (F3).
- На dev (2017–2021, строки с d ≤ 2021-11-30, т.е. t⁺ ≤ 2021-12-31) тот же ряд даёт М17 **0,533165** — перемерено здесь; воспроизведение `T3.S0.h22.s42` совпадает с печатным на 21 097 строках dev: max |Δ ln F| = 1,8·10⁻¹⁵ (`--known`). Печатный ряд на dev **хуже F3** (0,5265, +1,3 %); на full лучше (0,8444 против 0,9280) — по `GIPOTEZY.md` 97 % разрыва даёт один год, 2022 (S0 3,199 против 4,010 у F3, `ITOG.md` разд. 2).
- Печатный S0 на h5 (`S0.print.h5`, ITOG) на dev даёт 2,03 из-за 2017–2018 годов (5,29 / 3,48), в 2019 — 0,3815 (хвост теста 2019 держит лучше GF175 0,404); на h1 — 0,3034 dev.

## 3. Состав 234 = 23 + 211
- 23 собственных (`data.OWN_FEATURES`): rv, rsv_pos, rsv_neg, rv_morning, rv_midday, rv_evening, volume, close, bv, jump, rskew, rkurt, rv_annualized, bv_annualized, jump_annualized, rv_d, rv_w, rv_2w, rv_m, rv_q, jump_lag1, jump_lag5, jump_lag22. Их аудит — вне задания (внешние 211; собственные признаки пересчитывались в М0, `docs/otchety/2026-10-25_vneshnie_dannye.md`).
- 211 внешних = **99 индексы MOEX** (11 индексов × 9: `rv_X`, `close_X`, `idx_X_rv_annualized_{lag1,ret1,ret5,ret22,ma5,ma22,vol22}`) + **80 Yahoo** (10 рядов × 8: уровень и `yahoo_X_{lag1,ret1,ret5,ret22,ma5,ma22,vol22}`) + **32 макро** (8 рядов × 4: уровень, lag1, diff1, diff22). Код построения — `moex_volatility/src/data/external_features.py` (`ExternalFeatureBuilder`): ряды соединяются с днём акции по дате d без сдвига, сдвиг на 1 день есть только у `*_lag1`.
- Входы построителя (в data-root): `moex_discovery/data/dataset_final/02_external/{rv_moex,yahoo,macro}.parquet`, сырьё `external/yahoo/raw`, `external/macro/raw`, бары `02_external/candles_10m`.

## 4. Отчёт XGBoost о заглядывании (копия `PhD_Vol_trading_gl3v_xgb`, ветка gl3-v-xgb, только чтение)
- `docs/plany/xgb/spec/S_UTECHKI.csv` (U1, U6), `docs/plany/xgb/razl/RAZL_ZAGLYAD.csv`: «135 из 211» — не результат теста XGBoost, а ссылка на М0 (`docs/otchety/2026-10-25_vneshnie_dannye.md:1, 39–48`, 25.10.2026): 135 = число внешних признаков, чьё значение в матрице as-of изменилось: Yahoo 80, месячная макро (cpi_ru, cpi_us, unemp_us, m2_ru, pmi_ru) 20, si_fut 4, fed_rate 4, CNYRUB_TOM 9, RVI 9, RGBI 9. Причины в отчёте: закрытие США дня t, месячные метки начала периода, вечерняя сессия (до 23:50), DFF/si_fut.
- U6 (XGBoost, dev): шаг X1a — внешние as-of — ухудшил D1 dev на +0,1 / +1,3 / +4,1 % (h1 / h5 / h22): точность печатного ряда выше, чем без заглядывания. Это гипотеза для сверки; вердикт по каждому признаку вынесен собственным тестом (`AUDIT_S0.csv`, `AUDIT_SVERKA_M0.csv`).
- Что уже «чисто» в проекте: действующие версии LightGBM (F3, MON, ENS.K) обучены на `mix_med` = 23 собственных из `features_all` + 211 внешних из `features_pit_v3` (as-of по правилам М0). Различие печатного S0 и F3: dart против gbdt, 1 зерно против 3, матрица диссертации против PIT, D-деление против P-деления.

## 5. Команды (из корня копии)
- `python3 -W ignore -m models_v2.gl3v.lgbm_s0 --data-root /Users/nilysenok/Developer/PhD_Vol_trading_gl3v --audit` — пересчёт `AUDIT_*.csv`.
- `python3 -W ignore -m models_v2.gl3v.lgbm_s0 --data-root /Users/nilysenok/Developer/PhD_Vol_trading_gl3v --known` — известные ответы.

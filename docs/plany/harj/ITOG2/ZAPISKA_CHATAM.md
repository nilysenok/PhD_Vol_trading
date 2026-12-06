# Записка для чатов XGBoost, LightGBM и гибрида: базовая HAR-J
Статус: базовая (решение владельца 06.12.2026, блок 11); разработка; отложенная выборка (с 02.03.2026) не открывалась.
**Версия:** `K14.L6250.J5-6-8-10-12.W62.U125` (кратко K14.W62): степень 0,625; J_t и лаги 5, 6, 8, 10, 12; окно 62 мес.; порог фильтра 1,25; по бумагам, 10 параметров на бумагу. Переоценка раз в год, обучение якоря года Y — до конца Y−2.
**Ряды (абсолютные пути рабочей копии `gl3-v-harj`):**
- full, даты прогноза 2017–2025: `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady/HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h{1,5,22}.parquet` (и `.csv`)
- тест 2019 (отдельный прогон): `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady/HARJ_K14.L6250.J5-6-8-10-12.W62.U125_T2019_h{1,5,22}.parquet`
- дневные потери: `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady/HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_{full,T2019}_h{1,5,22}.parquet`
- январь–февраль 2026: `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady_2026/HARJ_K14.L6250.J5-6-8-10-12.W62.U125_Y2026_h{1,5,22}.parquet`
Схема: `ticker, date, tp, f, rv, step, repl` (тест 2019 — плюс `rol`; потери — плюс `loss, god, v_m17, tp_le_2025`); `f` — прогноз RV дня `tp`.
**Каноническое чтение А:** по ГОДУ ДАТЫ прогноза 2017–2025, rv > 0 — строки `v_m17` в файлах потерь; М17 — среднее по 17 бумагам среднего QLIKE бумаги.
**Чтение чата XGBoost (Б):** отсечка по дате ЦЕЛИ (`tp` ≤ 31.12.2025) — снимает строки конца декабря 2025; у теста 2019 чтения равны. Число базовой в обоих чтениях, full:

| число | чтение А | чтение Б | строк снято |
|---|---|---|---|
| h1 full | 0.482459 | 0.482583 | 17 |
| h5 full | 0.729579 | 0.730143 | 85 |
| h22 full | 0.901400 | 0.904356 | 374 |

**Шесть чисел** (цель / факт / отклонение), чтение А, два периода (тест 2019 от периода не зависит):

| число | цель | до 2025 | откл,% | до 03.02 |  откл,% |
|---|---|---|---|---|---|
| h1 full | 0.480 | 0.482459 | +0.51 | 0.483852 | +0.80 |
| h5 full | 0.740 | 0.729579 | -1.41 | 0.728382 | -1.57 |
| h22 full | 0.900 | 0.901400 | +0.16 | 0.901050 | +0.12 |
| h1 т2019 | 0.297 | 0.298536 | +0.52 | 0.298536 | +0.52 |
| h5 т2019 | 0.413 | 0.407206 | -1.40 | 0.407206 | -1.40 |
| h22 т2019 | 0.456 | 0.462513 | +1.43 | 0.462513 | +1.43 |

Прежняя базовая K11.Jl15 осталась рядом как строка сравнения: `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady/HARJ_K11.Jl15_*` (24 файла, sha256 прежние). Подробности — `ITOG2/ITOG.md`, `ryady/README.md`. Спецификация и `sha256` рядов (parquet):

```
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h1.parquet — e7d87a9e1ea6c1a48f05763b93d120c39970ef0e8e059142dd2ee6377926afe2
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h5.parquet — 4918b33c57e222cfc2a4d09d4ce5a90bd39f818f6e043d7c35f60f050426a91e
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h22.parquet — 99d8bdf53b5104101989d41777a8f401c4160d53354dbfa4abc4329f01aa3b73
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_T2019_h1.parquet — b8b659c39e48bd96dc3c033eeeb9c6e0c84ccdc9a6ed527c6de80e292a5b5ffc
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_T2019_h5.parquet — ecc0afd418a9aaf5afd48e831b30275785bd85ec90b6e6aa39d51c1c1523b948
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_T2019_h22.parquet — 299d60a4f33ab67273ada9da2f724c0970459b2a9a8ab19d8ab958ca7d296041
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_full_h1.parquet — 24156058fcec176b52ffe7476887c98d7622f33b8dd57a016a54796939490c92
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_full_h5.parquet — 386dba4c1ce3aecf810a35a142d71b8d390deacd831435e76ffef34f0c29fff0
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_full_h22.parquet — a6662471014507bd280bec89cad4235344c468b49f3f2a56a3c50cee53d745c3
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_T2019_h1.parquet — 44957fe6a65a90a80e84e4dccc343918605aa89dce4dff63d3f9ca09c1c367e6
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_T2019_h5.parquet — 0e48e8ca566f4129d1acb0793cddcecb5892ca055e366af849c19d108cb21d70
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_T2019_h22.parquet — f5e1ec96efed6fbc31cde7cf300610f486a05cfb1d50b759cbc334987e5d56c2
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_Y2026_h1.parquet — e80a233d7cae186b48bd704958d854ce29056127090e1f6ff86301c7b040add0
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_Y2026_h5.parquet — 686e1d4ba25ef1b85033c0940e21ce31108646f7edfae45352a1b46831393334
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_Y2026_h22.parquet — 357628e9e98500ebf8afe80374552dabc5cd973098dc92e168954aa4b795ac46
```

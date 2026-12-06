# Ряды прогнозов и потери HAR-J, версия `K14.L6250.J5-6-8-10-12.W62.U125`: степень формы 0.625; J_t и лаги 5, 6, 8, 10, 12; окно оценки 62 мес.; порог фильтра 1.25

Статус: разработка; **кандидат, не базовая (базовая HAR-J — K11.Jl15 до решения владельца)**; отложенная выборка (с 02.03.2026) не открывалась. Прогнозы 2026 года (якорь 2026, дата цели не позже 03.02.2026) — отдельный каталог `../ryady_2026/` (там свой `README.md` с sha256).

Ряды получены движком `harj_centr` (карточка `docs/plany/harj/CENTR/K14/KARTOCHKA.md`). Сверка с движком: в `CENTR/K14/STUPENI.csv` у клетки записаны суммы рядов `sha_full_h1`, `sha_full_h5`, `sha_full_h22` — это **не sha256 файла**, а sha256 по столбцам `ticker`, `date`, `f` (побитно) и `repl` ряда движка в порядке (бумага, дата) (`harj_centr/ct_dvizhok.py`, `series_sha`); с суммами файлов из списка ниже они не совпадают, и это нормально. Сумма по правилу, посчитанная по файлам full этой версии, сверена с записью в `STUPENI.csv`: h1 — совпала, h5 — совпала, h22 — совпала.

## Файлы

- `HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h{1,5,22}.parquet` и `.csv` — full (даты прогноза 2017–2025, год по дате прогноза). Строк: h1 39492 (замен 163), h5 39492 (замен 55), h22 39492 (замен 33).
- `HARJ_K14.L6250.J5-6-8-10-12.W62.U125_T2019_h{1,5,22}.parquet` и `.csv` — отдельный прогон теста 2019 (обучение 2014–2017, цель ≤ 31.12.2017; 2018 — валидация, 2019 — тест). Строк: h1 8602 (val2018 4318, test2019 4284; замен 1), h5 8602 (val2018 4318, test2019 4284; замен 0), h22 8602 (val2018 4318, test2019 4284; замен 0).
- `HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_full_h{1,5,22}.*` и `HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_T2019_h{1,5,22}.*` — дневные потери QLIKE (full и тест 2019 — разными файлами).

Схема — как у базовой (`docs/plany/harj/ITOG2/ryady/README.md`): столбцы рядов `ticker, date, tp, f, rv, step, repl` (тест 2019 — плюс `rol`); `repl` — прогноз заменён фильтром; в файлах потерь добавлены `loss` (QLIKE = r − ln r − 1, r = rv / f; пусто при rv ≤ 0), `god` (год даты прогноза), `v_m17` (строка входит в М17, чтение А), `tp_le_2025` (дата цели не позже 31.12.2025, чтение Б), у теста — `rol`. Строки rv ≤ 0 остаются в файле. Доля замен — замены / все строки ряда.

## Самопроверка

М17 (среднее по 17 бумагам среднего QLIKE бумаги), чтение А, 2017–2025: h1 = 0.482459; h5 = 0.729579; h22 = 0.901400. Чтение Б (без строк с датой цели после 31.12.2025): h1 = 0.482583; h5 = 0.730143; h22 = 0.904356. Тест 2019: h1 = 0.298536; h5 = 0.407206; h22 = 0.462513.

```python
import pandas as pd
d = pd.read_parquet("docs/plany/harj/KANDIDAT/ryady/HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_full_h22.parquet")
A = d[d["v_m17"]].groupby("ticker")["loss"].mean().mean()                      # чтение А: 0.901400
B = d[d["v_m17"] & d["tp_le_2025"]].groupby("ticker")["loss"].mean().mean()   # чтение Б: 0.904356
t = pd.read_parquet("docs/plany/harj/KANDIDAT/ryady/HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_T2019_h22.parquet")
T = t[t["v_m17"]].groupby("ticker")["loss"].mean().mean()                      # тест 2019: 0.462513
```

Ряд d_t для теста Дибольда — Мариано собирается по двум файлам потерь так же, как у базовой (общие строки окна М17, вес строки 1 / (17 · n бумаги)); готовая таблица теста против базовой — `../DM_S_BAZOVOJ.csv`, `../ITOG.md`, раздел «Отличие от базовой».

Контроль М17 по ряду прогнозов `docs/plany/harj/KANDIDAT/ryady/HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h22.parquet` (функции проекта): 0.901400.

## sha256

Контрольные суммы (файл — сумма):

```
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_T2019_h1.csv — cd406a077d0d7dfb8c686fd793e7cd941687e2d977ae427d42dfcb7e52c3ba99
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_T2019_h1.parquet — 44957fe6a65a90a80e84e4dccc343918605aa89dce4dff63d3f9ca09c1c367e6
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_T2019_h22.csv — 19196693c072e378239ec3410a6783bdb4c7bfac15faee143957758bffe7b2e1
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_T2019_h22.parquet — f5e1ec96efed6fbc31cde7cf300610f486a05cfb1d50b759cbc334987e5d56c2
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_T2019_h5.csv — 29986d3c259ded8021b9102586a632342e92213e008e16b9b3bf733b89a97308
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_T2019_h5.parquet — 0e48e8ca566f4129d1acb0793cddcecb5892ca055e366af849c19d108cb21d70
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_full_h1.csv — 7b33d51cb92c2e556a38654ab9ba81698d4e68381836444625935d56632f16d2
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_full_h1.parquet — 24156058fcec176b52ffe7476887c98d7622f33b8dd57a016a54796939490c92
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_full_h22.csv — aad7ff7307a3b2ae6e675821c81ee53f7aa6c127a18d1e2d72a13127b60c43b1
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_full_h22.parquet — a6662471014507bd280bec89cad4235344c468b49f3f2a56a3c50cee53d745c3
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_full_h5.csv — 6d06ab669b5fe40cc6b657e6616cd4a1588dfd8f2226b1babc27f375c5b9943d
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_full_h5.parquet — 386dba4c1ce3aecf810a35a142d71b8d390deacd831435e76ffef34f0c29fff0
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_T2019_h1.csv — 5614dba31e2f39d49fa1a0e714bccdca0045d7d0263c808f512ea96fb60403eb
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_T2019_h1.parquet — b8b659c39e48bd96dc3c033eeeb9c6e0c84ccdc9a6ed527c6de80e292a5b5ffc
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_T2019_h22.csv — 53dd1c34aee6be779fc04e33ab5045eeb8e7c349784d1becef1ed4137cf90263
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_T2019_h22.parquet — 299d60a4f33ab67273ada9da2f724c0970459b2a9a8ab19d8ab958ca7d296041
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_T2019_h5.csv — 8772453cf09162253bd8d27678eb09c525a4fd7c18df05efb620920193abc876
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_T2019_h5.parquet — ecc0afd418a9aaf5afd48e831b30275785bd85ec90b6e6aa39d51c1c1523b948
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h1.csv — 7be247232bf490f2820b4a9001bf379076b491eaa1a7987384404975b70af0c7
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h1.parquet — e7d87a9e1ea6c1a48f05763b93d120c39970ef0e8e059142dd2ee6377926afe2
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h22.csv — 2c946de721ee1578d935d6d45d9fd9bde2dba8f862859147d21e93f1b91ff67c
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h22.parquet — 99d8bdf53b5104101989d41777a8f401c4160d53354dbfa4abc4329f01aa3b73
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h5.csv — ba1c704a038cda4249842e58d973cdc42984a85fa8f0dd2b82f7c22051337e1b
HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h5.parquet — 4918b33c57e222cfc2a4d09d4ce5a90bd39f818f6e043d7c35f60f050426a91e
```

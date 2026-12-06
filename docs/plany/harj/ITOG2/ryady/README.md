# Ряды прогнозов и потери HAR-J, версия `K14.L6250.J5-6-8-10-12.W62.U125`: степень формы 0.625; J_t и лаги 5, 6, 8, 10, 12; окно оценки 62 мес.; порог фильтра 1.25

Статус: разработка; **базовая (решение владельца 06.12.2026, блок 11)**; отложенная выборка (с 02.03.2026) не открывалась. Прогнозы 2026 года (якорь 2026, дата цели не позже 03.02.2026) — отдельный каталог `../ryady_2026/` (там свой `README.md` с sha256).

Ряды получены движком `harj_centr` (карточка `docs/plany/harj/CENTR/K14/KARTOCHKA.md`). Сверка с движком: в `CENTR/K14/STUPENI.csv` у клетки записаны суммы рядов `sha_full_h1`, `sha_full_h5`, `sha_full_h22` — это **не sha256 файла**, а sha256 по столбцам `ticker`, `date`, `f` (побитно) и `repl` ряда движка в порядке (бумага, дата) (`harj_centr/ct_dvizhok.py`, `series_sha`); с суммами файлов из списка ниже они не совпадают, и это нормально. Сумма по правилу, посчитанная по файлам full этой версии, сверена с записью в `STUPENI.csv`: h1 — совпала, h5 — совпала, h22 — совпала.

## Файлы

- `HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h{1,5,22}.parquet` и `.csv` — full (даты прогноза 2017–2025, год по дате прогноза). Строк: h1 39492 (замен 163), h5 39492 (замен 55), h22 39492 (замен 33).
- `HARJ_K14.L6250.J5-6-8-10-12.W62.U125_T2019_h{1,5,22}.parquet` и `.csv` — отдельный прогон теста 2019 (обучение 2014–2017, цель ≤ 31.12.2017; 2018 — валидация, 2019 — тест). Строк: h1 8602 (val2018 4318, test2019 4284; замен 1), h5 8602 (val2018 4318, test2019 4284; замен 0), h22 8602 (val2018 4318, test2019 4284; замен 0).
- `HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_full_h{1,5,22}.*` и `HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_T2019_h{1,5,22}.*` — дневные потери QLIKE (full и тест 2019 — разными файлами).

Схема — общая для всех версий пакета: столбцы рядов `ticker, date, tp, f, rv, step, repl` (тест 2019 — плюс `rol`); `repl` — прогноз заменён фильтром; в файлах потерь добавлены `loss` (QLIKE = r − ln r − 1, r = rv / f; пусто при rv ≤ 0), `god` (год даты прогноза), `v_m17` (строка входит в М17, чтение А), `tp_le_2025` (дата цели не позже 31.12.2025, чтение Б), у теста — `rol`. Строки rv ≤ 0 остаются в файле. Доля замен — замены / все строки ряда.

## Самопроверка

М17 (среднее по 17 бумагам среднего QLIKE бумаги), чтение А, 2017–2025: h1 = 0.482459; h5 = 0.729579; h22 = 0.901400. Чтение Б (без строк с датой цели после 31.12.2025): h1 = 0.482583; h5 = 0.730143; h22 = 0.904356. Тест 2019: h1 = 0.298536; h5 = 0.407206; h22 = 0.462513.

```python
import pandas as pd
d = pd.read_parquet("docs/plany/harj/ITOG2/ryady/HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_full_h22.parquet")
A = d[d["v_m17"]].groupby("ticker")["loss"].mean().mean()                      # чтение А: 0.901400
B = d[d["v_m17"] & d["tp_le_2025"]].groupby("ticker")["loss"].mean().mean()   # чтение Б: 0.904356
t = pd.read_parquet("docs/plany/harj/ITOG2/ryady/HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_T2019_h22.parquet")
T = t[t["v_m17"]].groupby("ticker")["loss"].mean().mean()                      # тест 2019: 0.462513
```

Ряд d_t для теста Дибольда — Мариано собирается по двум файлам потерь так же, как у базовой (общие строки окна М17, вес строки 1 / (17 · n бумаги)); готовая таблица теста против K11.Jl15 — `../DM_S_K11.csv`, `../ITOG.md`, раздел «Сравнение с K11.Jl15 и другими версиями».

Контроль М17 по ряду прогнозов `docs/plany/harj/ITOG2/ryady/HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h22.parquet` (функции проекта): 0.901400.

## Строка сравнения: K11.Jl15 (прежняя базовая, до 06.12.2026)

Рядом лежат 24 файла `HARJ_K11.Jl15_*` (full, тест 2019 и дневные потери; те же схема и столбцы, sha256 прежние — список ниже). Это строка сравнения, не базовая; рабочий пример чтения её файла потерь:

```python
import pandas as pd
d = pd.read_parquet("docs/plany/harj/ITOG2/ryady/HARJ_K11.Jl15_POTERI_full_h22.parquet")
A = d[d["v_m17"]].groupby("ticker")["loss"].mean().mean()  # чтение А: 0.882000
```

## Ряд d_t для теста Дибольда — Мариано: K14.W62 против K11.Jl15

Ряд d_t собирается по двум файлам потерь в одной схеме: `a` — версия (базовая K14.L6250.J5-6-8-10-12.W62.U125), `b` — база сравнения (K11.Jl15); общие строки окна М17 (`v_m17` у обоих), вес строки 1 / (17 · n бумаги), сумма по бумагам даты. Сумма ряда равна М17(b) − М17(a) на общих строках: так ряд строит `stat/core.py` (`d_series`); лаг и поправку задаёт выбранный вариант теста, готовые статистики — `../DM_S_K11.csv`, `../ITOG.md`. Пример исполняется целиком из корня репозитория (h22, full):

```python
import pandas as pd
a = pd.read_parquet("docs/plany/harj/ITOG2/ryady/HARJ_K14.L6250.J5-6-8-10-12.W62.U125_POTERI_full_h22.parquet")
b = pd.read_parquet("docs/plany/harj/ITOG2/ryady/HARJ_K11.Jl15_POTERI_full_h22.parquet")
m = a.merge(b, on=["ticker", "date"], suffixes=("_a", "_b"))
m = m[m["v_m17_a"] & m["v_m17_b"]]
n = m.groupby("ticker")["loss_a"].transform("size")
d_t = ((m["loss_b"] - m["loss_a"]) / (17 * n)).groupby(m["date"]).sum().sort_index()
print(len(d_t), d_t.sum())  # 2325 -0.019400
```

Сумма ряда -0.019400 — «разность_М17» строки «full 2017–2025, проект, h22» в `../DM_S_K11.csv`; «+» — версия лучше базы сравнения.

## sha256

Контрольные суммы всех файлов каталога (файл — сумма). Сначала базовая K14.L6250.J5-6-8-10-12.W62.U125 (24 файла), затем строка сравнения K11.Jl15 (24 файла):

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

```
HARJ_K11.Jl15_POTERI_T2019_h1.csv — 4a264b5dd4b2db2f52a44730bd0190f3881c72c582a124761d75e661f113b498
HARJ_K11.Jl15_POTERI_T2019_h1.parquet — 96aeb1e5ee5d4a2ec01ca34a2c65e8cc1d8952c0394aa7c7493527e02c7854a6
HARJ_K11.Jl15_POTERI_T2019_h22.csv — b89cb830525f0b0a49a3d59b04ebb9044815a04af93c268e6f808a4995037821
HARJ_K11.Jl15_POTERI_T2019_h22.parquet — 91cc640e0b5e31698e055072379d23afa89ef1ea84c34ac5c2356c1dcb545a8a
HARJ_K11.Jl15_POTERI_T2019_h5.csv — 9c470a3ab0b0cb6553a466303a36937616563c19723a7a20f216228fa10b4479
HARJ_K11.Jl15_POTERI_T2019_h5.parquet — 47f67456b6b0d4b2db08f9818a26f365b6a0f86aa82e3755976b15d8e942eefc
HARJ_K11.Jl15_POTERI_full_h1.csv — 307adcddee49dd4ecc49b82c4a7d9e48a5850f04f7a6360b3a820ba35963399e
HARJ_K11.Jl15_POTERI_full_h1.parquet — bd1b545ce659965aa4671fb289e28d2cba9b6aad543102695f4fbb883d785f2d
HARJ_K11.Jl15_POTERI_full_h22.csv — e47fbf5946edb7e32bfa421bb9f0f7ab226060db63bd5bf515b714030b706e55
HARJ_K11.Jl15_POTERI_full_h22.parquet — 8daaf1d1219bc327532975826dd6001530ecf3e07d26c9550df2ad64f631104a
HARJ_K11.Jl15_POTERI_full_h5.csv — 99ddf014de968b79a9adbd30f135fc4f2f0e99ab3ef884b54ba3798cba0d1ced
HARJ_K11.Jl15_POTERI_full_h5.parquet — 460748625fea4a968de8aefd33f30a2c9cab3fa4c9bc4d7f9d96bce4c9e40688
HARJ_K11.Jl15_T2019_h1.csv — 7669ff2c36dac7a9241f52bfa4e2359d0b35b78e4efa955119caf025c6abaaa6
HARJ_K11.Jl15_T2019_h1.parquet — c3b626e2aace7a16da3e2ec1a2645df21e99cdf1e7ecdcaae0f7841059986096
HARJ_K11.Jl15_T2019_h22.csv — d07deef21e93e24aa6ee9703564a72f51b235f164af1ce2274a39580990b4ef9
HARJ_K11.Jl15_T2019_h22.parquet — 5d04760692f6a3a144ea27cadbf2d69e73cff3d54363663e36a67169f748e20a
HARJ_K11.Jl15_T2019_h5.csv — 9e9cfe32f3f9cf50bac98cd2bb6b58d8567fa4a735df0c9844a9bf857530f58a
HARJ_K11.Jl15_T2019_h5.parquet — 943a477d894b4a338f6f015c9d67de9398ffedc09e0df26f8e51762f078bd366
HARJ_K11.Jl15_h1.csv — 27d175737764bcf942adc58cab41698e21fcb6dba96d7005e826cd23c9456ca8
HARJ_K11.Jl15_h1.parquet — 44f79a9669a7e6905780a5e31299e17a326eb08827eb8305324896b1599c153b
HARJ_K11.Jl15_h22.csv — 964c04b11274022fbea76218aad512c1fa1cf22f98ac7ed461a95b54af4e214d
HARJ_K11.Jl15_h22.parquet — 8584c5d62bf00c899e212d6ccd5550200165295470174ff25cd2fa19801945eb
HARJ_K11.Jl15_h5.csv — 9dfded6b29240987f32bd42adf8d375d9c4e78c7af202a59a14192b2ed820fb8
HARJ_K11.Jl15_h5.parquet — 0eeddbad2152550688a68ace3d9f1d83628d42ea6cf3f3fdff09062882e31388
```

# Ряды прогнозов и потери HAR-J, версия `K11.Jl15`

Статус: разработка; **строка сравнения, прежняя базовая (до 06.12.2026; базовая HAR-J — K14.L6250.J5-6-8-10-12.W62.U125; решение владельца 06.12.2026, блок 11)**; отложенная выборка (с 02.03.2026) не открывалась. Прогнозы 2026 года (якорь 2026, дата цели не позже 03.02.2026) — отдельный каталог `../ryady_2026/` (там свой `README.md` с sha256).

Ряды версии получены вне этого пакета; сверки с `STUPENI.csv` нет (клетки нет в `CENTR/`).

## Файлы

- `HARJ_K11.Jl15_h{1,5,22}.parquet` и `.csv` — full (даты прогноза 2017–2025, год по дате прогноза). Строк: h1 39492 (замен 141), h5 39492 (замен 50), h22 39492 (замен 32).
- `HARJ_K11.Jl15_T2019_h{1,5,22}.parquet` и `.csv` — отдельный прогон теста 2019 (обучение 2014–2017, цель ≤ 31.12.2017; 2018 — валидация, 2019 — тест). Строк: h1 8602 (val2018 4318, test2019 4284; замен 1), h5 8602 (val2018 4318, test2019 4284; замен 0), h22 8602 (val2018 4318, test2019 4284; замен 0).
- `HARJ_K11.Jl15_POTERI_full_h{1,5,22}.*` и `HARJ_K11.Jl15_POTERI_T2019_h{1,5,22}.*` — дневные потери QLIKE (full и тест 2019 — разными файлами).

Схема — как у базовой (`docs/plany/harj/ITOG2/ryady/README.md`): столбцы рядов `ticker, date, tp, f, rv, step, repl` (тест 2019 — плюс `rol`); `repl` — прогноз заменён фильтром; в файлах потерь добавлены `loss` (QLIKE = r − ln r − 1, r = rv / f; пусто при rv ≤ 0), `god` (год даты прогноза), `v_m17` (строка входит в М17, чтение А), `tp_le_2025` (дата цели не позже 31.12.2025, чтение Б), у теста — `rol`. Строки rv ≤ 0 остаются в файле. Доля замен — замены / все строки ряда.

## Самопроверка

М17 (среднее по 17 бумагам среднего QLIKE бумаги), чтение А, 2017–2025: h1 = 0.488425; h5 = 0.725221; h22 = 0.882000. Чтение Б (без строк с датой цели после 31.12.2025): h1 = 0.488591; h5 = 0.725761; h22 = 0.884785. Тест 2019: h1 = 0.300500; h5 = 0.406838; h22 = 0.464379.

```python
import pandas as pd
d = pd.read_parquet("docs/plany/harj/SRAVN_K11/ryady/HARJ_K11.Jl15_POTERI_full_h22.parquet")
A = d[d["v_m17"]].groupby("ticker")["loss"].mean().mean()                      # чтение А: 0.882000
B = d[d["v_m17"] & d["tp_le_2025"]].groupby("ticker")["loss"].mean().mean()   # чтение Б: 0.884785
t = pd.read_parquet("docs/plany/harj/SRAVN_K11/ryady/HARJ_K11.Jl15_POTERI_T2019_h22.parquet")
T = t[t["v_m17"]].groupby("ticker")["loss"].mean().mean()                      # тест 2019: 0.464379
```

Ряд d_t для теста Дибольда — Мариано собирается по двум файлам потерь так же, как у базовой (общие строки окна М17, вес строки 1 / (17 · n бумаги)); готовая таблица теста против базовой — `../DM_S_BAZOVOJ.csv`, `../ITOG.md`, раздел «Отличие от базовой».

Контроль М17 по ряду прогнозов `docs/plany/harj/SRAVN_K11/ryady/HARJ_K11.Jl15_h22.parquet` (функции проекта): 0.882000.

## sha256

Контрольные суммы (файл — сумма):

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

# Записка чатам гибрида: XGBoost по тикерам, принятая версия и опора без деревьев (X-032, 08.12.2026)

Статус: разработка; данные после 27.02.2026 не читались; отложенная выборка с 02.03.2026 не открывалась; новых пар не открывалось, `POPYTKI.csv` не менялся.

## Что принято владельцем

Решением X-032 версия круга 11 принята базовой и не меняется (в версии по горизонтам: h1 — общие деревья, доля 1, форма T2v; h5 и h22 — общие деревья, доля 0,25, форма T2a). Опора версии называется так: логарифмическая HAR по панели 17 бумаг (части HAR-J в логарифмической связи, общие для 17 бумаг наклоны, своя константа бумаги; оценка раз в год). Имя ступени в файлах — `T28lxc62g_0`; название «K14» относится только к базовой HAR-J, с которой сравниваем.

## Шесть чисел версии (чтение А; цели из `krug_11/CELI_K11.csv`)

| число     | цель  | до 2025  | до 03.02 | взята |
|-----------|-------|----------|----------|-------|
| h1 full   | 0.390 | 0.377919 | 0.379806 | да    |
| h1 т2019  | 0.270 | 0.269554 | 0.269554 | да    |
| h5 full   | 0.930 | 0.670719 | 0.669070 | да    |
| h5 т2019  | 0.385 | 0.379763 | 0.379763 | да    |
| h22 full  | 1.100 | 0.801046 | 0.800816 | да    |
| h22 т2019 | 0.459 | 0.430517 | 0.430517 | да    |

Тест 2019 от периода не зависит. Опора без деревьев во втором периоде (до 03.02.2026) не считалась: ячеек опоры якоря 2026 в `period2/` нет.

## Опора без деревьев и версия: full, чтения А и Б

| h   | версия А | версия Б | опора А  | опора Б  |
|-----|----------|----------|----------|----------|
| h1  | 0.377919 | 0.378051 | 0.376777 | 0.376910 |
| h5  | 0.670719 | 0.671226 | 0.656525 | 0.656993 |
| h22 | 0.801046 | 0.803130 | 0.776789 | 0.778562 |

## Тест 2019 (строки 2019 года общего прогона)

| h   | версия   | опора    |
|-----|----------|----------|
| h1  | 0.269554 | 0.279621 |
| h5  | 0.379763 | 0.386649 |
| h22 | 0.430517 | 0.444231 |

## Что дают деревья сверх опоры (версия к опоре, p теста разности потерь)

| окно | h1             | h5             | h22            |
|------|----------------|----------------|----------------|
| full | +0.3 % (0.825) | +2.2 % (0.174) | +3.1 % (0.132) |
| 2019 | -3.6 % (0.000) | -1.8 % (0.000) | -3.1 % (0.018) |

На full деревья опору не улучшают (версия хуже опоры на всех трёх горизонтах), в 2019 году улучшают; выигрыш у базовой HAR-J на full даёт опора.

## Ряды и потери (абсолютные пути)

- версия:
  `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/ryady_x032/XGB_BAZA_h{1,5,22}.parquet`
  (и `.csv`), `XGB_BAZA_T2019_h*`, потери
  `XGB_BAZA_POTERI_{full,T2019}_h*`; файлы побайтно равны
  прежним `ryady_x026/XGB_X026_*`.
- опора без деревьев:
  `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/ryady_x032/OPORA_LOGHAR_h{1,5,22}.parquet`,
  `OPORA_LOGHAR_T2019_h*`, потери
  `OPORA_LOGHAR_POTERI_{full,T2019}_h*`.
- база сравнения (только чтение):
  `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady/`.

Схема: `ticker, date, tp, f, rv, step, repl`; у версии ещё `opora` (опора в той же форме); у тестов 2019 ещё `rol`; у потерь ещё `loss, god, v_m17, tp_le_2025`. У опоры `f` — прогноз в форме версии своего горизонта; на h22 есть столбец `f_dev` — тот же прогноз в лучшей по dev форме (T2v); `repl` — как в ряду версии (выходные), у самой опоры замен нет. Строк на горизонт 39492 (full), ключи и rv равны рядам базовой HAR-J.

## Пример чтения

```python
import pandas as pd
o = pd.read_parquet("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/ryady_x032/OPORA_LOGHAR_POTERI_full_h22.parquet")
A = o[o["v_m17"]].groupby("ticker")["loss"].mean().mean()                      # чтение А
B = o[o["v_m17"] & o["tp_le_2025"]].groupby("ticker")["loss"].mean().mean()   # чтение Б
```

## Оговорки

- Потолок: версия выбрана среди 1876 пар, открытых на full и
  2019 (`POPYTKI.csv`); числа full и 2019 — потолок, не
  независимая оценка; запас h1 по тесту 2019 — 0,2 %.
- Тест 2019 — год общего прогона, а не отдельный прогон с
  обучением 2014–2017, как у HAR-J; сравнение с отдельным
  прогоном HAR-J по обучающему окну не строго одинаково.
- `repl` у XGBoost — «поправка деревьев не применена»
  (выходные), у HAR-J — «заменён фильтром»: столбец один,
  смысл разный.
- Правила круга 11 (ограничение скачка, доли, запрет по
  выходным, общие наклоны) придуманы после просмотра full
  круга 10; приняты владельцем.
- Строки конца декабря 2025 (17 / 85 / 374) входят в чтение
  А; цель — из панели до 03.02.2026.
- Сноска к номеру 12: номер 12 в журнале просмотров — запись
  о строках конца декабря 2025, не круг отбора; кругов
  отбора 11 (шесть строк `PROSMOTRY.csv`).

## Строки 2026 года (`period2/`)

Версия за январь–февраль 2026 не записана рядами; она берётся из `data/regen/gl3v/XGBTIK/period2/cells/` (якорь 2026):

```python
from models_v2.gl3v.xgbtik import st39_period as P   # из корня репозитория, OMP_NUM_THREADS=1
fr, got, left = P.version_frame("T28lxc62gv25", "T2a", 22)   # date, ticker, rv, f, tdate за якоря 2017–2026
s = P.select_period(fr)                                       # цель не позже 03.02.2026
```

Ряды базовой HAR-J за 2026 год — `…_gl3v_harj/docs/plany/harj/ITOG2/ryady_2026/`. Опоры без деревьев за 2026 год нет.

## sha256 (parquet; все 48 файлов — `RYADY_X032.md`)

```
OPORA_LOGHAR_POTERI_T2019_h1.parquet
  a0256593a9fe64222f1b8a09c9bf925b
  61a00022e9b0c062ab2329277dd066e3
OPORA_LOGHAR_POTERI_T2019_h22.parquet
  3d0705335961f24276b309720e9aeae5
  8b3f0bb60186d60c87b83ea9404e52ca
OPORA_LOGHAR_POTERI_T2019_h5.parquet
  c85fb8e529c270b3e5edd7be0b157715
  57a01c0cae1f7b54cbdf7bc2f2782fd2
OPORA_LOGHAR_POTERI_full_h1.parquet
  9615cfa996db198e7cd57fb04b2c6c64
  e63ff755a647ed8285f3ddaf6bf06a67
OPORA_LOGHAR_POTERI_full_h22.parquet
  4758f34de404be232d2ecb1943f9409c
  01b48907cbdcf63e1a8e034a35e27a0a
OPORA_LOGHAR_POTERI_full_h5.parquet
  f4041b9cafe30636a20c52ca1b3d07c7
  12f9bd1d7d14566faa383b1756150cfc
OPORA_LOGHAR_T2019_h1.parquet
  c26b7749631a46e36f7e90bc99036dfd
  2d7a172d9f8df6fc538e1c968d34da56
OPORA_LOGHAR_T2019_h22.parquet
  ddcf04a41b32862db8b8bd1acfade760
  8c9b80400feef4a30783d9e88c1d9ff4
OPORA_LOGHAR_T2019_h5.parquet
  4725e97314ac8afd16329712c481e49d
  b6c639371cf75066056347e5e9d8bb7d
OPORA_LOGHAR_h1.parquet
  c517c7fb7fa5f908c004a2f7554121db
  a399ca20ab9c9e6c7d495378ce485362
OPORA_LOGHAR_h22.parquet
  a335ae88d9c6dfec311cb9f76bb2ea75
  8fd641bdda86dbb18560991dbb7dfc5f
OPORA_LOGHAR_h5.parquet
  2733dbfa0f1cc6de4a992fb389a72b48
  a2d477975cd914fbf7718fff4c2c5f3f
XGB_BAZA_POTERI_T2019_h1.parquet
  7298d6a11b31828ee14afcc30d297005
  024f4522f1dbc21cff11546e6423d265
XGB_BAZA_POTERI_T2019_h22.parquet
  981a20aa11e4c32abe50de7b1d72e985
  123d2ab2d0741f275ca5a261277f4cce
XGB_BAZA_POTERI_T2019_h5.parquet
  d12319c91cff85ea160531c6a703f340
  3acc8435d9b586bd7eef73df9714aaaa
XGB_BAZA_POTERI_full_h1.parquet
  4a3916243bbe3e818a22c39ad7662ccd
  5a2ce637627f72783f14c412ed22c60e
XGB_BAZA_POTERI_full_h22.parquet
  c72ca794bf70a25582b33799a13c47d8
  65731bb2f73023728cd089253cbed5bd
XGB_BAZA_POTERI_full_h5.parquet
  68eb6524451c37ca93fc60bd9a342e79
  3bf6011c91dd0d978de763abb23c14d1
XGB_BAZA_T2019_h1.parquet
  bae0ad01450ce0f75f8c9570fd259fd2
  04e647b6e28b6c2d8296a28423dc04e2
XGB_BAZA_T2019_h22.parquet
  8bd8010605af588be526b2bbe970ccbb
  4f1eb406025699c4ca03cfe4ea3ebe10
XGB_BAZA_T2019_h5.parquet
  4b6acf72acdd399f6afc93d49ff7b057
  6ec55f50f7b66f819c8aa9953a713781
XGB_BAZA_h1.parquet
  e058c9e44fee62e4d039f1afb934ce29
  64448602b92b6aabcc03b926c01ed899
XGB_BAZA_h22.parquet
  30206709db0eb22be0ba85f16cdb9955
  22b510671a1073dff8900ec8e1ae19f0
XGB_BAZA_h5.parquet
  9de15f5127e0e2232e8c61c8e284ec52
  a08ff66db9f77571003605ae89575bed
```

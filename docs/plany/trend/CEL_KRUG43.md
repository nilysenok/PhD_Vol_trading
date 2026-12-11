Кандидаты по исходному mean17: {'G43B': 'S4-H4-p40-m3-L-f0+ove20q50+mf100e50+hDN50+ch126a63top3wS50+dv'}

# CEL_KRUG43 — разработка ≤30.12.2021

Выбор по selection43.csv: orig17 + календарная доходность. Исторические wr_t/mera_k сохранены рядом. Нулевая мера по активным не объявляет победу по orig17.
Основной названный кандидат только +dv. Raw/reference/exd справочные; численные столбцы sidecar24 сохранены для обоих вариантов.
ОТСТУПЛЕНИЕ38 сохранено: окна/пороги wpa — одна идея. Круг43 содержит TR17/overlap/close-high-age идеи.
A: единый rawclose+netD reference17 для dv/raw/exd, без комиссии и без равенства с H1-реинвестированием; календарная ставка. B: overlap соседних дневных диапазонов. C: возраст последнего максимума close. Только полностью завершённые данные.
Точный wr_orig основы: 51.882352941176464; SHA256 ряда: ea5732f413e2d250a633bec800afdc964a9b0adc44d28f186cc1337fd467eeb0

Семейства без кандидата: {'G43A': 'no eligible nonduplicate original-mean17 candidate', 'G43C': 'no eligible nonduplicate original-mean17 candidate'}
Перекрытие с открытыми рядами требует отдельного допуска; это отчёт разработки.

- **G43A01**: `S4-H4-p40-m3-L-f0+tre63q0+mf100e50+hDN50+ch126a63top3wS50+dv`
- **G43A02**: `S4-H4-p40-m3-L-f0+tre63q2+mf100e50+hDN50+ch126a63top3wS50+dv`
- **G43A03**: `S4-H4-p40-m3-L-f0+tre126q0+mf100e50+hDN50+ch126a63top3wS50+dv`
- **G43A04**: `S4-H4-p40-m3-L-f0+tre126q2+mf100e50+hDN50+ch126a63top3wS50+dv`
- **G43B01**: `S4-H4-p40-m3-L-f0+ove10q50+mf100e50+hDN50+ch126a63top3wS50+dv`
- **G43B02**: `S4-H4-p40-m3-L-f0+ove10q75+mf100e50+hDN50+ch126a63top3wS50+dv`
- **G43B03**: `S4-H4-p40-m3-L-f0+ove20q50+mf100e50+hDN50+ch126a63top3wS50+dv`
- **G43B04**: `S4-H4-p40-m3-L-f0+ove20q75+mf100e50+hDN50+ch126a63top3wS50+dv`
- **G43C01**: `S4-H4-p40-m3-L-f0+hage63a5+mf100e50+hDN50+ch126a63top3wS50+dv`
- **G43C02**: `S4-H4-p40-m3-L-f0+hage63a10+mf100e50+hDN50+ch126a63top3wS50+dv`
- **G43C03**: `S4-H4-p40-m3-L-f0+hage126a5+mf100e50+hDN50+ch126a63top3wS50+dv`
- **G43C04**: `S4-H4-p40-m3-L-f0+hage126a10+mf100e50+hDN50+ch126a63top3wS50+dv`

## G43A common raw-net-cash TR17 over calendar rate

### G43A01

```
показатель           dv       raw
Шарп              0.915     0.716
дох.кал%         17.061   14.2598
эксп%           43.1059   43.1059
сделок/г        8.52552   8.52552
прос%          -17.1318  -19.0082
orig17%         50.5824   50.1059
active%         50.5824   50.1059
Шарп1             0.831     0.766
Шарп2             1.051     0.644
next              0.934     0.733
dd_port%         -14.83    -14.83
activeмера%     3.09894   22.1739
origмера%       3.09894   22.1739
origK%          8.46052   25.3623
лагШ%          0.543478   22.1739
лагдох%               0   3.65001
лагпрос%              0         0
лагorigдни%     3.09894   4.01172
next дох.кал%   17.3158   14.5046
```

Допуск: False; Sharpe whole/halves; orig17 below control

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 100.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 0.915; комиссия за весь период,% 7.091666666666669; корреляция с основой 0.8546077235990994; точное совпадение P/G/C False

dv; активных 17/17; доля без<30 (диагностика): 50.582352941176474

```
бумага  дней позиции  доля%
AFLT             160     50
ALRS             105   57.1
HYDR              83   48.2
IRAO             234   52.1
LKOH              78   48.7
LSRG              94   44.7
MGNT              92   48.9
MOEX             112   49.1
MTLR              58   48.3
MTSS             103   51.5
NVTK              89   55.1
OGKB             153     51
PHOR             125   51.2
RTKM              51     51
SBER             234   53.4
TATN              98     49
VTBR              85   50.6
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней   приб%
2015  147    78       0     0     0  1452  50.275
2016  139    14       0     0     0   254  48.819
2017  140    80       0     0     0  1023  47.898
2018  141   118       0     0     0  1889  49.815
2019  145    68       0     0     0  1349  54.633
2020  129    58       0     0     0  1296  52.932
2021  142    24       0     0     0   187  51.337
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0     33      45     0
2016            0        0     14       0     0
2017            0        0     80       0     0
2018            0        0    118       0     0
2019            0        0     68       0     0
2020            0        0     58       0     0
2021            0        0     24       0     0
```

Reference43 provenance: {'benchmark_formula': 'product(1+k[a]/365) on calendar (firstClose,lastClose], known asof', 'benchmark_rate': 'raw Market.rate: production D.read_rate(RATE_MACRO,key_rate_cbr/100), same effective-key-rate signal; not report kr_diss', 'cash_policy': 'old DIV.read_svod unit_mult once, with_dividends(False) tax once; accepted-event absence D0, not coverage certification', 'convention': 'daily equal rebalance, not H1 reinvestment', 'dividend': 'already-net; no second tax/unit multiplier', 'tickers': ['AFLT', 'ALRS', 'HYDR', 'IRAO', 'LKOH', 'LSRG', 'MGNT', 'MOEX', 'MTLR', 'MTSS', 'NVTK', 'OGKB', 'PHOR', 'RTKM', 'SBER', 'TATN', 'VTBR'], 'version': 'daily-rebalanced17-old-net-cash-v1'}
Невалидных TR-интервалов: 29

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 100.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 0.716; комиссия за весь период,% 7.091666666666669; корреляция с основой 0.8448232748520549; точное совпадение P/G/C False

raw; активных 17/17; доля без<30 (диагностика): 50.10588235294117

```
бумага  дней позиции  доля%
AFLT             160     50
ALRS             105   57.1
HYDR              83   45.8
IRAO             234   52.1
LKOH              78   47.4
LSRG              94   44.7
MGNT              92   48.9
MOEX             112   49.1
MTLR              58   48.3
MTSS             103   50.5
NVTK              89   52.8
OGKB             153   50.3
PHOR             125   51.2
RTKM              51     51
SBER             234     53
TATN              98     49
VTBR              85   50.6
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней   приб%
2015  147    78       0     0     0  1452  50.207
2016  139    14       0     0     0   254  48.819
2017  140    80       0     0     0  1023  47.214
2018  141   118       0     0     0  1889  49.550
2019  145    68       0     0     0  1349  53.595
2020  129    58       0     0     0  1296  52.778
2021  142    24       0     0     0   187  51.337
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0     33      45     0
2016            0        0     14       0     0
2017            0        0     80       0     0
2018            0        0    118       0     0
2019            0        0     68       0     0
2020            0        0     58       0     0
2021            0        0     24       0     0
```

Reference43 provenance: {'benchmark_formula': 'product(1+k[a]/365) on calendar (firstClose,lastClose], known asof', 'benchmark_rate': 'raw Market.rate: production D.read_rate(RATE_MACRO,key_rate_cbr/100), same effective-key-rate signal; not report kr_diss', 'cash_policy': 'old DIV.read_svod unit_mult once, with_dividends(False) tax once; accepted-event absence D0, not coverage certification', 'convention': 'daily equal rebalance, not H1 reinvestment', 'dividend': 'already-net; no second tax/unit multiplier', 'tickers': ['AFLT', 'ALRS', 'HYDR', 'IRAO', 'LKOH', 'LSRG', 'MGNT', 'MOEX', 'MTLR', 'MTSS', 'NVTK', 'OGKB', 'PHOR', 'RTKM', 'SBER', 'TATN', 'VTBR'], 'version': 'daily-rebalanced17-old-net-cash-v1'}
Невалидных TR-интервалов: 29
### G43A02

```
показатель           dv       raw
Шарп              0.797     0.661
дох.кал%        13.6903   11.9081
эксп%           34.2824   34.2824
сделок/г        6.75452   6.75452
прос%          -15.8441  -17.4006
orig17%         50.3706   49.9294
active%         50.3706   49.9294
Шарп1             0.838      0.82
Шарп2             0.738     0.422
next              0.819     0.682
dd_port%         -14.08    -16.69
activeмера%     13.3696   28.1522
origмера%       13.3696   28.1522
origK%          7.91704   24.2029
лагШ%           13.3696   28.1522
лагдох%         7.49829     19.54
лагпрос%              0         0
лагorigдни%     3.50462   4.34979
next дох.кал%   13.9568    12.164
```

Допуск: False; Sharpe whole/halves; calendar income; orig17 below control

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 100.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 0.797; комиссия за весь период,% 5.591666666666667; корреляция с основой 0.7862554029537231; точное совпадение P/G/C False

dv; активных 17/17; доля без<30 (диагностика): 50.37058823529412

```
бумага  дней позиции  доля%
AFLT             131   51.9
ALRS              86   60.5
HYDR              77   48.1
IRAO             146   52.7
LKOH              49     49
LSRG              82   46.3
MGNT              86   51.2
MOEX              72     50
MTLR              58   48.3
MTSS              61     41
NVTK              44   54.5
OGKB             150   51.3
PHOR             125   51.2
RTKM              51     51
SBER             164   51.2
TATN              76   52.6
VTBR              66   45.5
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней   приб%
2015  147   108       0     0     0  1911  49.555
2016  139    27       0     0     0   649  54.083
2017  140    92       0     0     0  1226  47.553
2018  141   126       0     0     0  1994  49.448
2019  145    91       0     0     0  1718  53.842
2020  129    59       0     0     0  1437  53.723
2021  142    35       0     0     0   338  53.254
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0     63      45     0
2016            0        0     27       0     0
2017            0        0     92       0     0
2018            0        0    126       0     0
2019            0        0     91       0     0
2020            0        0     59       0     0
2021            0        0     35       0     0
```

Reference43 provenance: {'benchmark_formula': 'product(1+k[a]/365) on calendar (firstClose,lastClose], known asof', 'benchmark_rate': 'raw Market.rate: production D.read_rate(RATE_MACRO,key_rate_cbr/100), same effective-key-rate signal; not report kr_diss', 'cash_policy': 'old DIV.read_svod unit_mult once, with_dividends(False) tax once; accepted-event absence D0, not coverage certification', 'convention': 'daily equal rebalance, not H1 reinvestment', 'dividend': 'already-net; no second tax/unit multiplier', 'tickers': ['AFLT', 'ALRS', 'HYDR', 'IRAO', 'LKOH', 'LSRG', 'MGNT', 'MOEX', 'MTLR', 'MTSS', 'NVTK', 'OGKB', 'PHOR', 'RTKM', 'SBER', 'TATN', 'VTBR'], 'version': 'daily-rebalanced17-old-net-cash-v1'}
Невалидных TR-интервалов: 29

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 100.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 0.661; комиссия за весь период,% 5.591666666666667; корреляция с основой 0.7804395608107323; точное совпадение P/G/C False

raw; активных 17/17; доля без<30 (диагностика): 49.92941176470589

```
бумага  дней позиции  доля%
AFLT             131   51.9
ALRS              86   60.5
HYDR              77   45.5
IRAO             146   52.7
LKOH              49   46.9
LSRG              82   46.3
MGNT              86   51.2
MOEX              72     50
MTLR              58   48.3
MTSS              61     41
NVTK              44   52.3
OGKB             150   50.7
PHOR             125   51.2
RTKM              51     51
SBER             164   51.2
TATN              76   52.6
VTBR              66   45.5
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней   приб%
2015  147   108       0     0     0  1911  49.451
2016  139    27       0     0     0   649  53.775
2017  140    92       0     0     0  1226  46.982
2018  141   126       0     0     0  1994  49.198
2019  145    91       0     0     0  1718  52.852
2020  129    59       0     0     0  1437  53.445
2021  142    35       0     0     0   338  52.959
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0     63      45     0
2016            0        0     27       0     0
2017            0        0     92       0     0
2018            0        0    126       0     0
2019            0        0     91       0     0
2020            0        0     59       0     0
2021            0        0     35       0     0
```

Reference43 provenance: {'benchmark_formula': 'product(1+k[a]/365) on calendar (firstClose,lastClose], known asof', 'benchmark_rate': 'raw Market.rate: production D.read_rate(RATE_MACRO,key_rate_cbr/100), same effective-key-rate signal; not report kr_diss', 'cash_policy': 'old DIV.read_svod unit_mult once, with_dividends(False) tax once; accepted-event absence D0, not coverage certification', 'convention': 'daily equal rebalance, not H1 reinvestment', 'dividend': 'already-net; no second tax/unit multiplier', 'tickers': ['AFLT', 'ALRS', 'HYDR', 'IRAO', 'LKOH', 'LSRG', 'MGNT', 'MOEX', 'MTLR', 'MTSS', 'NVTK', 'OGKB', 'PHOR', 'RTKM', 'SBER', 'TATN', 'VTBR'], 'version': 'daily-rebalanced17-old-net-cash-v1'}
Невалидных TR-интервалов: 29
### G43A03

```
показатель           dv       raw
Шарп              0.838     0.683
дох.кал%        15.0112    12.896
эксп%           36.8647   36.8647
сделок/г         7.2664    7.2664
прос%          -17.0371  -18.6347
orig17%         51.3353   50.9118
active%         51.3353   50.9118
Шарп1             0.674     0.662
Шарп2               1.1     0.718
next               0.86     0.704
dd_port%         -25.97    -28.58
activeмера%     8.91304   25.7609
origмера%       8.91304   25.7609
origK%          6.43153   23.4058
лагШ%           8.91304   25.7609
лагдох%               0   12.8652
лагпрос%              0         0
лагorigдни%     1.65652   2.46788
next дох.кал%   15.2906   13.1654
```

Допуск: False; Sharpe whole/halves; orig17 below control

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 100.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 0.838; комиссия за весь период,% 6.166666666666668; корреляция с основой 0.815669322890331; точное совпадение P/G/C False

dv; активных 17/17; доля без<30 (диагностика): 52.0

```
бумага  дней позиции  доля%
AFLT             249   52.2
ALRS             119   57.1
HYDR             102     48
IRAO             228   54.4
LKOH              47   59.6
LSRG              97   48.5
MGNT              92   52.2
MOEX             150   50.7
MTLR              58   48.3
MTSS             129   54.3
NVTK              86     50
OGKB              99   47.5
PHOR             113   48.7
RTKM              27   40.7
SBER              88   51.1
TATN              39   56.4
VTBR              83     53
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней   приб%
2015  147   103       0     0     0  1819  49.478
2016  139    10       0     0     0   200  48.500
2017  140    56       0     0     0   967  52.120
2018  141   125       0     0     0  1965  49.517
2019  145    66       0     0     0  1218  53.120
2020  129    60       0     0     0  1200  52.667
2021  142    19       0     0     0   104  46.154
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0     25      78     0
2016            0        0     10       0     0
2017            0        0     56       0     0
2018            0        0    125       0     0
2019            0        0     66       0     0
2020            0        0     60       0     0
2021            0        0     19       0     0
```

Reference43 provenance: {'benchmark_formula': 'product(1+k[a]/365) on calendar (firstClose,lastClose], known asof', 'benchmark_rate': 'raw Market.rate: production D.read_rate(RATE_MACRO,key_rate_cbr/100), same effective-key-rate signal; not report kr_diss', 'cash_policy': 'old DIV.read_svod unit_mult once, with_dividends(False) tax once; accepted-event absence D0, not coverage certification', 'convention': 'daily equal rebalance, not H1 reinvestment', 'dividend': 'already-net; no second tax/unit multiplier', 'tickers': ['AFLT', 'ALRS', 'HYDR', 'IRAO', 'LKOH', 'LSRG', 'MGNT', 'MOEX', 'MTLR', 'MTSS', 'NVTK', 'OGKB', 'PHOR', 'RTKM', 'SBER', 'TATN', 'VTBR'], 'version': 'daily-rebalanced17-old-net-cash-v1'}
Невалидных TR-интервалов: 29

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 100.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 0.683; комиссия за весь период,% 6.166666666666668; корреляция с основой 0.8081331768283198; точное совпадение P/G/C False

raw; активных 17/17; доля без<30 (диагностика): 51.55

```
бумага  дней позиции  доля%
AFLT             249   52.2
ALRS             119   57.1
HYDR             102   46.1
IRAO             228   54.4
LKOH              47   57.4
LSRG              97   48.5
MGNT              92   52.2
MOEX             150   50.7
MTLR              58   48.3
MTSS             129   53.5
NVTK              86   48.8
OGKB              99   47.5
PHOR             113   48.7
RTKM              27   40.7
SBER              88     50
TATN              39   56.4
VTBR              83     53
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней   приб%
2015  147   103       0     0     0  1819  49.368
2016  139    10       0     0     0   200  48.500
2017  140    56       0     0     0   967  51.603
2018  141   125       0     0     0  1965  49.364
2019  145    66       0     0     0  1218  52.135
2020  129    60       0     0     0  1200  52.417
2021  142    19       0     0     0   104  46.154
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0     25      78     0
2016            0        0     10       0     0
2017            0        0     56       0     0
2018            0        0    125       0     0
2019            0        0     66       0     0
2020            0        0     60       0     0
2021            0        0     19       0     0
```

Reference43 provenance: {'benchmark_formula': 'product(1+k[a]/365) on calendar (firstClose,lastClose], known asof', 'benchmark_rate': 'raw Market.rate: production D.read_rate(RATE_MACRO,key_rate_cbr/100), same effective-key-rate signal; not report kr_diss', 'cash_policy': 'old DIV.read_svod unit_mult once, with_dividends(False) tax once; accepted-event absence D0, not coverage certification', 'convention': 'daily equal rebalance, not H1 reinvestment', 'dividend': 'already-net; no second tax/unit multiplier', 'tickers': ['AFLT', 'ALRS', 'HYDR', 'IRAO', 'LKOH', 'LSRG', 'MGNT', 'MOEX', 'MTLR', 'MTSS', 'NVTK', 'OGKB', 'PHOR', 'RTKM', 'SBER', 'TATN', 'VTBR'], 'version': 'daily-rebalanced17-old-net-cash-v1'}
Невалидных TR-интервалов: 29
### G43A04

```
показатель            dv       raw
Шарп               0.853     0.715
дох.кал%         14.7864   12.9507
эксп%            34.3412   34.3412
сделок/г          6.7604    6.7604
прос%             -15.41  -16.7082
orig17%          51.0118      50.6
active%          51.0118      50.6
Шарп1              0.819     0.807
Шарп2              0.909     0.582
next               0.872     0.733
dd_port%          -22.62    -25.23
activeмера%      7.28261   22.2826
origмера%        7.28261   22.2826
origK%           9.85507   25.3986
лагШ%            7.28261   22.2826
лагдох%        0.0919466   12.4955
лагпрос%               0         0
лагorigдни%      2.27631   3.06513
next дох.кал%    15.0129   13.1684
```

Допуск: False; Sharpe whole/halves; calendar income; orig17 below control

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 100.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 0.853; комиссия за весь период,% 5.725; корреляция с основой 0.7935234232021393; точное совпадение P/G/C False

dv; активных 17/17; доля без<30 (диагностика): 51.65625

```
бумага  дней позиции  доля%
AFLT             249   51.8
ALRS             119   57.1
HYDR              81   49.4
IRAO             228   54.4
LKOH              47   59.6
LSRG              90   47.8
MGNT              64     50
MOEX             138   50.7
MTLR              58   48.3
MTSS              82   47.6
NVTK              86     50
OGKB              99   47.5
PHOR             103   50.5
RTKM              27   40.7
SBER              88   51.1
TATN              39   56.4
VTBR              81   54.3
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней   приб%
2015  147   113       0     0     0  1961  49.057
2016  139    11       0     0     0   222  49.099
2017  140    69       0     0     0  1126  51.510
2018  141   139       0     0     0  2093  49.068
2019  145    77       0     0     0  1341  52.573
2020  129    65       0     0     0  1338  53.288
2021  142    19       0     0     0   104  46.154
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0     35      78     0
2016            0        0     11       0     0
2017            0        0     69       0     0
2018            0        0    139       0     0
2019            0        0     77       0     0
2020            0        0     65       0     0
2021            0        0     19       0     0
```

Reference43 provenance: {'benchmark_formula': 'product(1+k[a]/365) on calendar (firstClose,lastClose], known asof', 'benchmark_rate': 'raw Market.rate: production D.read_rate(RATE_MACRO,key_rate_cbr/100), same effective-key-rate signal; not report kr_diss', 'cash_policy': 'old DIV.read_svod unit_mult once, with_dividends(False) tax once; accepted-event absence D0, not coverage certification', 'convention': 'daily equal rebalance, not H1 reinvestment', 'dividend': 'already-net; no second tax/unit multiplier', 'tickers': ['AFLT', 'ALRS', 'HYDR', 'IRAO', 'LKOH', 'LSRG', 'MGNT', 'MOEX', 'MTLR', 'MTSS', 'NVTK', 'OGKB', 'PHOR', 'RTKM', 'SBER', 'TATN', 'VTBR'], 'version': 'daily-rebalanced17-old-net-cash-v1'}
Невалидных TR-интервалов: 29

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 100.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 0.715; комиссия за весь период,% 5.725; корреляция с основой 0.7864487327091646; точное совпадение P/G/C False

raw; активных 17/17; доля без<30 (диагностика): 51.21874999999999

```
бумага  дней позиции  доля%
AFLT             249   51.8
ALRS             119   57.1
HYDR              81   46.9
IRAO             228   54.4
LKOH              47   57.4
LSRG              90   47.8
MGNT              64     50
MOEX             138   50.7
MTLR              58   48.3
MTSS              82   47.6
NVTK              86   48.8
OGKB              99   47.5
PHOR             103   50.5
RTKM              27   40.7
SBER              88     50
TATN              39   56.4
VTBR              81   54.3
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней   приб%
2015  147   113       0     0     0  1961  48.955
2016  139    11       0     0     0   222  49.099
2017  140    69       0     0     0  1126  50.977
2018  141   139       0     0     0  2093  48.829
2019  145    77       0     0     0  1341  51.529
2020  129    65       0     0     0  1338  52.915
2021  142    19       0     0     0   104  46.154
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0     35      78     0
2016            0        0     11       0     0
2017            0        0     69       0     0
2018            0        0    139       0     0
2019            0        0     77       0     0
2020            0        0     65       0     0
2021            0        0     19       0     0
```

Reference43 provenance: {'benchmark_formula': 'product(1+k[a]/365) on calendar (firstClose,lastClose], known asof', 'benchmark_rate': 'raw Market.rate: production D.read_rate(RATE_MACRO,key_rate_cbr/100), same effective-key-rate signal; not report kr_diss', 'cash_policy': 'old DIV.read_svod unit_mult once, with_dividends(False) tax once; accepted-event absence D0, not coverage certification', 'convention': 'daily equal rebalance, not H1 reinvestment', 'dividend': 'already-net; no second tax/unit multiplier', 'tickers': ['AFLT', 'ALRS', 'HYDR', 'IRAO', 'LKOH', 'LSRG', 'MGNT', 'MOEX', 'MTLR', 'MTSS', 'NVTK', 'OGKB', 'PHOR', 'RTKM', 'SBER', 'TATN', 'VTBR'], 'version': 'daily-rebalanced17-old-net-cash-v1'}
Невалидных TR-интервалов: 29

## G43B past adjacent-range overlap

### G43B01

```
показатель           dv       raw
Шарп              1.152     0.914
дох.кал%        22.6041    19.008
эксп%           51.9059   51.9059
сделок/г        9.95526   9.95526
прос%          -18.2682  -19.9276
orig17%         52.5706   52.0941
active%         52.5706   52.0941
Шарп1             1.025     0.965
Шарп2               1.4     0.846
next              1.167     0.928
dd_port%         -16.53    -16.53
activeмера%           0  0.652174
origмера%             0  0.652174
origK%          0.20284  0.747028
лагШ%                 0  0.652174
лагдох%               0         0
лагпрос%              0         0
лагorigдни%           0   0.20284
next дох.кал%   22.8006   19.1898
```

Допуск: True; 

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 100.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 1.152; комиссия за весь период,% 7.8916666666666675; корреляция с основой 0.8922570647127569; точное совпадение P/G/C False

dv; активных 17/17; доля без<30 (диагностика): 52.570588235294125

```
бумага  дней позиции  доля%
AFLT             231   51.9
ALRS              80   57.5
HYDR              97   49.5
IRAO             297   53.2
LKOH             212   51.9
LSRG             136   49.3
MGNT             115   49.6
MOEX             116   54.3
MTLR              84   53.6
MTSS             114   52.6
NVTK             211   53.1
OGKB             176   55.7
PHOR             112   55.4
RTKM              68   54.4
SBER             241   51.5
TATN             129   51.2
VTBR             100     49
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней   приб%
2015  147    26       0     0     0   522  50.000
2016  139    30       0     0     0   603  53.400
2017  140    35       0     0     0   455  46.154
2018  141    39       0     0     0   696  51.293
2019  145    39       0     0     0   666  50.901
2020  129    24       0     0     0   492  50.813
2021  142    33       0     0     0   533  49.906
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0     26       0     0
2016            0        0     30       0     0
2017            0        0     35       0     0
2018            0        0     39       0     0
2019            0        0     39       0     0
2020            0        0     24       0     0
2021            0        0     33       0     0
```

Reference43 provenance: {}
Невалидных TR-интервалов: 0

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 100.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 0.914; комиссия за весь период,% 7.8916666666666675; корреляция с основой 0.8830584593066657; точное совпадение P/G/C False

raw; активных 17/17; доля без<30 (диагностика): 52.094117647058816

```
бумага  дней позиции  доля%
AFLT             231   51.5
ALRS              80   57.5
HYDR              97   48.5
IRAO             297   53.2
LKOH             212   51.4
LSRG             136   49.3
MGNT             115   48.7
MOEX             116   54.3
MTLR              84   53.6
MTSS             114   51.8
NVTK             211   52.6
OGKB             176   54.5
PHOR             112   55.4
RTKM              68   52.9
SBER             241     51
TATN             129   50.4
VTBR             100     49
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней   приб%
2015  147    26       0     0     0   522  49.617
2016  139    30       0     0     0   603  53.068
2017  140    35       0     0     0   455  45.714
2018  141    39       0     0     0   696  51.006
2019  145    39       0     0     0   666  49.550
2020  129    24       0     0     0   492  50.610
2021  142    33       0     0     0   533  49.906
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0     26       0     0
2016            0        0     30       0     0
2017            0        0     35       0     0
2018            0        0     39       0     0
2019            0        0     39       0     0
2020            0        0     24       0     0
2021            0        0     33       0     0
```

Reference43 provenance: {}
Невалидных TR-интервалов: 0
### G43B02

```
показатель           dv       raw
Шарп              1.215     0.916
дох.кал%        26.1614   21.2944
эксп%           64.5176   64.5176
сделок/г        12.1675   12.1675
прос%          -19.2394  -21.2435
orig17%         51.8824   51.4529
active%         51.8824   51.4529
Шарп1             1.075     0.964
Шарп2             1.491     0.854
next              1.237     0.938
dd_port%         -18.05    -18.05
activeмера%    0.608519   1.43115
origмера%      0.608519   1.43115
origK%          0.40568   1.17149
лагШ%                 0  0.434783
лагдох%               0         0
лагпрос%              0         0
лагorigдни%    0.608519   1.43115
next дох.кал%   26.5309   21.6556
```

Допуск: False; exact base P/G/C duplicate

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 100.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 1.215; комиссия за весь период,% 10.766666666666667; корреляция с основой 1.0; точное совпадение P/G/C True

dv; активных 17/17; доля без<30 (диагностика): 51.88235294117648

```
бумага  дней позиции  доля%
AFLT             285   52.6
ALRS             157     58
HYDR             152     48
IRAO             344   51.5
LKOH             258   51.9
LSRG             158   48.1
MGNT             147   49.7
MOEX             177   50.8
MTLR              84   53.6
MTSS             149     53
NVTK             329   52.6
OGKB             237   53.6
PHOR             226   51.8
RTKM              95   51.6
SBER             258   51.2
TATN             250   53.6
VTBR             113   50.4
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней  приб%
2015  147     0       0     0     0     0      —
2016  139     0       0     0     0     0      —
2017  140     0       0     0     0     0      —
2018  141     0       0     0     0     0      —
2019  145     0       0     0     0     0      —
2020  129     0       0     0     0     0      —
2021  142     0       0     0     0     0      —
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0      0       0     0
2016            0        0      0       0     0
2017            0        0      0       0     0
2018            0        0      0       0     0
2019            0        0      0       0     0
2020            0        0      0       0     0
2021            0        0      0       0     0
```

Reference43 provenance: {}
Невалидных TR-интервалов: 0

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 100.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 0.916; комиссия за весь период,% 10.766666666666667; корреляция с основой 0.9862244088712736; точное совпадение P/G/C False

raw; активных 17/17; доля без<30 (диагностика): 51.45294117647059

```
бумага  дней позиции  доля%
AFLT             285   52.3
ALRS             157     58
HYDR             152   46.7
IRAO             344   51.5
LKOH             258   51.6
LSRG             158   48.1
MGNT             147     49
MOEX             177   50.8
MTLR              84   53.6
MTSS             149   51.7
NVTK             329     52
OGKB             237   52.7
PHOR             226   51.8
RTKM              95   50.5
SBER             258   50.8
TATN             250   53.2
VTBR             113   50.4
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней  приб%
2015  147     0       0     0     0     0      —
2016  139     0       0     0     0     0      —
2017  140     0       0     0     0     0      —
2018  141     0       0     0     0     0      —
2019  145     0       0     0     0     0      —
2020  129     0       0     0     0     0      —
2021  142     0       0     0     0     0      —
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0      0       0     0
2016            0        0      0       0     0
2017            0        0      0       0     0
2018            0        0      0       0     0
2019            0        0      0       0     0
2020            0        0      0       0     0
2021            0        0      0       0     0
```

Reference43 provenance: {}
Невалидных TR-интервалов: 0
### G43B03

```
показатель           dv       raw
Шарп              1.286     0.984
дох.кал%        26.3326   21.5939
эксп%           59.7235   59.7235
сделок/г        11.1438   11.1438
прос%          -19.4341  -21.5365
orig17%         52.6294   52.1176
active%         52.6294   52.1176
Шарп1               1.1     0.984
Шарп2             1.687     1.015
next              1.294     0.991
dd_port%         -18.64    -18.64
activeмера%           0  0.157764
origмера%             0  0.157764
origK%          0.20284  0.747028
лагШ%                 0         0
лагдох%               0         0
лагпрос%              0         0
лагorigдни%           0  0.157764
next дох.кал%   26.4444   21.6951
```

Допуск: True; 

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 100.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 1.286; комиссия за весь период,% 9.133333333333333; корреляция с основой 0.9573997328967009; точное совпадение P/G/C False

dv; активных 17/17; доля без<30 (диагностика): 52.629411764705885

```
бумага  дней позиции  доля%
AFLT             244   51.6
ALRS             137   59.1
HYDR             135   46.7
IRAO             309   53.4
LKOH             258   51.9
LSRG             144   47.9
MGNT             132   50.8
MOEX             167   53.3
MTLR              71   59.2
MTSS              98     52
NVTK             260   51.5
OGKB             183   55.2
PHOR             187   52.9
RTKM              70   55.7
SBER             258   51.9
TATN             164   51.2
VTBR             113   50.4
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней   приб%
2015  147    21       0     0     0   310  48.065
2016  139    21       0     0     0   348  53.448
2017  140    20       0     0     0   260  43.846
2018  141    21       0     0     0   390  50.000
2019  145    27       0     0     0   467  50.535
2020  129    15       0     0     0   311  50.804
2021  142    21       0     0     0   410  52.439
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0     21       0     0
2016            0        0     21       0     0
2017            0        0     20       0     0
2018            0        0     21       0     0
2019            0        0     27       0     0
2020            0        0     15       0     0
2021            0        0     21       0     0
```

Reference43 provenance: {}
Невалидных TR-интервалов: 0

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 100.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 0.984; комиссия за весь период,% 9.133333333333333; корреляция с основой 0.943000617649034; точное совпадение P/G/C False

raw; активных 17/17; доля без<30 (диагностика): 52.11764705882353

```
бумага  дней позиции  доля%
AFLT             244   51.2
ALRS             137   59.1
HYDR             135   45.2
IRAO             309   53.4
LKOH             258   51.6
LSRG             144   47.9
MGNT             132     50
MOEX             167   53.3
MTLR              71   59.2
MTSS              98     50
NVTK             260   51.2
OGKB             183   54.1
PHOR             187   52.9
RTKM              70   54.3
SBER             258   51.6
TATN             164   50.6
VTBR             113   50.4
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней   приб%
2015  147    21       0     0     0   310  47.742
2016  139    21       0     0     0   348  53.161
2017  140    20       0     0     0   260  43.846
2018  141    21       0     0     0   390  49.744
2019  145    27       0     0     0   467  49.679
2020  129    15       0     0     0   311  50.161
2021  142    21       0     0     0   410  52.439
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0     21       0     0
2016            0        0     21       0     0
2017            0        0     20       0     0
2018            0        0     21       0     0
2019            0        0     27       0     0
2020            0        0     15       0     0
2021            0        0     21       0     0
```

Reference43 provenance: {}
Невалидных TR-интервалов: 0
### G43B04

```
показатель           dv       raw
Шарп              1.215     0.916
дох.кал%        26.1614   21.2944
эксп%           64.5176   64.5176
сделок/г        12.1675   12.1675
прос%          -19.2394  -21.2435
orig17%         51.8824   51.4529
active%         51.8824   51.4529
Шарп1             1.075     0.964
Шарп2             1.491     0.854
next              1.237     0.938
dd_port%         -18.05    -18.05
activeмера%    0.608519   1.43115
origмера%      0.608519   1.43115
origK%          0.40568   1.00669
лагШ%                 0  0.434783
лагдох%               0         0
лагпрос%              0         0
лагorigдни%    0.608519   1.43115
next дох.кал%   26.5309   21.6556
```

Допуск: False; exact base P/G/C duplicate

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 100.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 1.215; комиссия за весь период,% 10.766666666666667; корреляция с основой 1.0; точное совпадение P/G/C True

dv; активных 17/17; доля без<30 (диагностика): 51.88235294117648

```
бумага  дней позиции  доля%
AFLT             285   52.6
ALRS             157     58
HYDR             152     48
IRAO             344   51.5
LKOH             258   51.9
LSRG             158   48.1
MGNT             147   49.7
MOEX             177   50.8
MTLR              84   53.6
MTSS             149     53
NVTK             329   52.6
OGKB             237   53.6
PHOR             226   51.8
RTKM              95   51.6
SBER             258   51.2
TATN             250   53.6
VTBR             113   50.4
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней  приб%
2015  147     0       0     0     0     0      —
2016  139     0       0     0     0     0      —
2017  140     0       0     0     0     0      —
2018  141     0       0     0     0     0      —
2019  145     0       0     0     0     0      —
2020  129     0       0     0     0     0      —
2021  142     0       0     0     0     0      —
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0      0       0     0
2016            0        0      0       0     0
2017            0        0      0       0     0
2018            0        0      0       0     0
2019            0        0      0       0     0
2020            0        0      0       0     0
2021            0        0      0       0     0
```

Reference43 provenance: {}
Невалидных TR-интервалов: 0

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 100.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 0.916; комиссия за весь период,% 10.766666666666667; корреляция с основой 0.9862244088712736; точное совпадение P/G/C False

raw; активных 17/17; доля без<30 (диагностика): 51.45294117647059

```
бумага  дней позиции  доля%
AFLT             285   52.3
ALRS             157     58
HYDR             152   46.7
IRAO             344   51.5
LKOH             258   51.6
LSRG             158   48.1
MGNT             147     49
MOEX             177   50.8
MTLR              84   53.6
MTSS             149   51.7
NVTK             329     52
OGKB             237   52.7
PHOR             226   51.8
RTKM              95   50.5
SBER             258   50.8
TATN             250   53.2
VTBR             113   50.4
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней  приб%
2015  147     0       0     0     0     0      —
2016  139     0       0     0     0     0      —
2017  140     0       0     0     0     0      —
2018  141     0       0     0     0     0      —
2019  145     0       0     0     0     0      —
2020  129     0       0     0     0     0      —
2021  142     0       0     0     0     0      —
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0      0       0     0
2016            0        0      0       0     0
2017            0        0      0       0     0
2018            0        0      0       0     0
2019            0        0      0       0     0
2020            0        0      0       0     0
2021            0        0      0       0     0
```

Reference43 provenance: {}
Невалидных TR-интервалов: 0

## G43C latest maximum close session age

### G43C01

```
показатель           dv       raw
Шарп              0.631     0.592
дох.кал%        2.94422   2.79948
эксп%           5.01176   5.01176
сделок/г       0.706047  0.706047
прос%          -3.98706  -4.16647
orig17%         26.0059   26.0059
active%         55.2625   55.2625
Шарп1             0.354     0.354
Шарп2             0.933     0.848
next              0.649      0.61
dd_port%          -4.43     -4.43
activeмера%     80.1066   81.0846
origмера%       80.1066   81.0846
origK%          72.0589    75.939
лагШ%            31.413   35.6522
лагдох%         80.1066   81.0846
лагпрос%              0         0
лагorigдни%     50.1803   50.1803
next дох.кал%   3.01423   2.87067
```

Допуск: False; Sharpe whole/halves; calendar income; orig17 below control

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 50.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 0.631; комиссия за весь период,% 0.5; корреляция с основой 0.26012851512595125; точное совпадение P/G/C False

dv; активных 8/17; доля без<30 (диагностика): 61.8

```
бумага  дней позиции  доля%
AFLT              15   53.3
ALRS              33   63.6
HYDR               6   16.7
IRAO              24     75
LKOH               0      0
LSRG               7   57.1
MGNT              28   57.1
MOEX               0      0
MTLR               0      0
MTSS               0      0
NVTK              45     60
OGKB               0      0
PHOR              27   59.3
RTKM               0      0
SBER               0      0
TATN               0      0
VTBR               0      0
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней   приб%
2015  147   145       0     0     0  2419  48.987
2016  139   134       0     0     0  2671  51.778
2017  140   139       0     0     0  2092  47.371
2018  141   136       0     0     0  2064  48.837
2019  145   142       0     0     0  2380  51.303
2020  129   126       0     0     0  2363  51.502
2021  142   139       0     0     0  2022  50.148
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0    145       0     0
2016            0        0    134       0     0
2017            0        0    139       0     0
2018            0        0    136       0     0
2019            0        0    142       0     0
2020            0        0    126       0     0
2021            0        0    139       0     0
```

Reference43 provenance: {}
Невалидных TR-интервалов: 0

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 50.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 0.592; комиссия за весь период,% 0.5; корреляция с основой 0.25962947822977445; точное совпадение P/G/C False

raw; активных 8/17; доля без<30 (диагностика): 61.8

```
бумага  дней позиции  доля%
AFLT              15   53.3
ALRS              33   63.6
HYDR               6   16.7
IRAO              24     75
LKOH               0      0
LSRG               7   57.1
MGNT              28   57.1
MOEX               0      0
MTLR               0      0
MTSS               0      0
NVTK              45     60
OGKB               0      0
PHOR              27   59.3
RTKM               0      0
SBER               0      0
TATN               0      0
VTBR               0      0
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней   приб%
2015  147   145       0     0     0  2419  48.822
2016  139   134       0     0     0  2671  51.554
2017  140   139       0     0     0  2092  46.989
2018  141   136       0     0     0  2064  48.595
2019  145   142       0     0     0  2380  50.420
2020  129   126       0     0     0  2363  51.079
2021  142   139       0     0     0  2022  49.852
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0    145       0     0
2016            0        0    134       0     0
2017            0        0    139       0     0
2018            0        0    136       0     0
2019            0        0    142       0     0
2020            0        0    126       0     0
2021            0        0    139       0     0
```

Reference43 provenance: {}
Невалидных TR-интервалов: 0
### G43C02

```
показатель           dv       raw
Шарп              0.489     0.319
дох.кал%        6.35619   4.77817
эксп%           21.5118   21.5118
сделок/г        3.81265   3.81265
прос%          -11.4682  -12.2276
orig17%         45.7765   45.5412
active%         48.6375   48.3875
Шарп1             0.054     0.006
Шарп2             1.292     0.899
next              0.515     0.344
dd_port%         -18.66    -18.66
activeмера%     57.0528    67.715
origмера%       57.0528    67.715
origK%          61.7014   68.8096
лагШ%           46.8478   65.3261
лагдох%         57.0528    67.715
лагпрос%              0         0
лагorigдни%     12.3056   12.7564
next дох.кал%   6.59683   5.01646
```

Допуск: False; Sharpe whole/halves; calendar income; orig17 below control

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 100.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 0.489; комиссия за весь период,% 2.6750000000000003; корреляция с основой 0.529343793894514; точное совпадение P/G/C False

dv; активных 16/17; доля без<30 (диагностика): 51.3909090909091

```
бумага  дней позиции  доля%
AFLT              25     48
ALRS              66   59.1
HYDR              62   46.8
IRAO              91     56
LKOH              27   40.7
LSRG              32   46.9
MGNT              41     61
MOEX               9   55.6
MTLR              13   23.1
MTSS              54   44.4
NVTK             172   52.3
OGKB              59   57.6
PHOR              38     50
RTKM              11   45.5
SBER             136     50
TATN              51   41.2
VTBR               0      0
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней   приб%
2015  147   131       0     0     0  2203  49.206
2016  139   114       0     0     0  2390  52.427
2017  140   131       0     0     0  1894  47.730
2018  141   123       0     0     0  1815  48.595
2019  145   132       0     0     0  2266  51.324
2020  129   113       0     0     0  2178  51.745
2021  142   125       0     0     0  1793  50.084
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0    131       0     0
2016            0        0    114       0     0
2017            0        0    131       0     0
2018            0        0    123       0     0
2019            0        0    132       0     0
2020            0        0    113       0     0
2021            0        0    125       0     0
```

Reference43 provenance: {}
Невалидных TR-интервалов: 0

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 100.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 0.319; комиссия за весь период,% 2.6750000000000003; корреляция с основой 0.5235114898869405; точное совпадение P/G/C False

raw; активных 16/17; доля без<30 (диагностика): 51.02727272727273

```
бумага  дней позиции  доля%
AFLT              25     48
ALRS              66   59.1
HYDR              62   45.2
IRAO              91     56
LKOH              27   40.7
LSRG              32   46.9
MGNT              41     61
MOEX               9   55.6
MTLR              13   23.1
MTSS              54   44.4
NVTK             172   52.3
OGKB              59   55.9
PHOR              38     50
RTKM              11   45.5
SBER             136   49.3
TATN              51   41.2
VTBR               0      0
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней   приб%
2015  147   131       0     0     0  2203  49.024
2016  139   114       0     0     0  2390  52.176
2017  140   131       0     0     0  1894  47.307
2018  141   123       0     0     0  1815  48.320
2019  145   132       0     0     0  2266  50.530
2020  129   113       0     0     0  2178  51.331
2021  142   125       0     0     0  1793  49.805
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0    131       0     0
2016            0        0    114       0     0
2017            0        0    131       0     0
2018            0        0    123       0     0
2019            0        0    132       0     0
2020            0        0    113       0     0
2021            0        0    125       0     0
```

Reference43 provenance: {}
Невалидных TR-интервалов: 0
### G43C03

```
показатель           dv       raw
Шарп              0.706     0.706
дох.кал%        3.10543   3.10543
эксп%               4.7       4.7
сделок/г       0.564838  0.564838
прос%          -3.59353  -3.59353
orig17%         22.8118   22.8118
active%            55.4      55.4
Шарп1             0.496     0.496
Шарп2             0.926     0.926
next              0.726     0.726
dd_port%          -4.43     -4.43
activeмера%     79.0174   79.0174
origмера%       79.0174   79.0174
origK%           69.023   72.5771
лагШ%           23.2609   23.2609
лагдох%         79.0174   79.0174
лагпрос%              0         0
лагorigдни%     56.2993   56.2993
next дох.кал%   3.17957   3.17957
```

Допуск: False; Sharpe whole/halves; calendar income; orig17 below control

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 50.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 0.706; комиссия за весь период,% 0.4; корреляция с основой 0.2356489391504433; точное совпадение P/G/C False

dv; активных 7/17; доля без<30 (диагностика): 61.8

```
бумага  дней позиции  доля%
AFLT              15   53.3
ALRS              33   63.6
HYDR               6   16.7
IRAO              18   77.8
LKOH               0      0
LSRG               0      0
MGNT              28   57.1
MOEX               0      0
MTLR               0      0
MTSS               0      0
NVTK              45     60
OGKB               0      0
PHOR              27   59.3
RTKM               0      0
SBER               0      0
TATN               0      0
VTBR               0      0
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней   приб%
2015  147   145       0     0     0  2419  48.987
2016  139   135       0     0     0  2673  51.814
2017  140   139       0     0     0  2098  47.331
2018  141   137       0     0     0  2078  48.797
2019  145   143       0     0     0  2396  51.377
2020  129   127       0     0     0  2404  51.622
2021  142   140       0     0     0  2026  50.099
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0    145       0     0
2016            0        0    135       0     0
2017            0        0    139       0     0
2018            0        0    137       0     0
2019            0        0    143       0     0
2020            0        0    127       0     0
2021            0        0    140       0     0
```

Reference43 provenance: {}
Невалидных TR-интервалов: 0

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 50.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 0.706; комиссия за весь период,% 0.4; корреляция с основой 0.2356489391504433; точное совпадение P/G/C False

raw; активных 7/17; доля без<30 (диагностика): 61.8

```
бумага  дней позиции  доля%
AFLT              15   53.3
ALRS              33   63.6
HYDR               6   16.7
IRAO              18   77.8
LKOH               0      0
LSRG               0      0
MGNT              28   57.1
MOEX               0      0
MTLR               0      0
MTSS               0      0
NVTK              45     60
OGKB               0      0
PHOR              27   59.3
RTKM               0      0
SBER               0      0
TATN               0      0
VTBR               0      0
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней   приб%
2015  147   145       0     0     0  2419  48.822
2016  139   135       0     0     0  2673  51.590
2017  140   139       0     0     0  2098  46.949
2018  141   137       0     0     0  2078  48.556
2019  145   143       0     0     0  2396  50.501
2020  129   127       0     0     0  2404  51.206
2021  142   140       0     0     0  2026  49.803
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0    145       0     0
2016            0        0    135       0     0
2017            0        0    139       0     0
2018            0        0    137       0     0
2019            0        0    143       0     0
2020            0        0    127       0     0
2021            0        0    140       0     0
```

Reference43 provenance: {}
Невалидных TR-интервалов: 0
### G43C04

```
показатель          dv       raw
Шарп             0.723     0.552
дох.кал%       7.70415   6.27088
эксп%          18.6235   18.6235
сделок/г       3.20075   3.20075
прос%            -9.38  -9.87118
orig17%        43.0706   42.6824
active%        48.8133   48.3733
Шарп1            0.233     0.179
Шарп2            1.675     1.286
next             0.753     0.581
dd_port%         -14.6     -14.6
activeмера%    47.9449   57.6292
origмера%      47.9449   57.6292
origK%         61.3384   68.1205
лагШ%           21.413        40
лагдох%        47.9449   57.6292
лагпрос%             0         0
лагorigдни%    17.4893    18.233
next дох.кал%  7.96245   6.52505
```

Допуск: False; Sharpe whole/halves; calendar income; orig17 below control

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 100.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 0.723; комиссия за весь период,% 2.25; корреляция с основой 0.4697706257805473; точное совпадение P/G/C False

dv; активных 15/17; доля без<30 (диагностика): 52.63333333333334

```
бумага  дней позиции  доля%
AFLT              15   53.3
ALRS              47     66
HYDR              24   41.7
IRAO              85   55.3
LKOH              27   40.7
LSRG              25     44
MGNT              41     61
MOEX               3   33.3
MTLR               0      0
MTSS              54   44.4
NVTK             172   52.3
OGKB              59   57.6
PHOR              38     50
RTKM              11   45.5
SBER             136     50
TATN              35   37.1
VTBR               0      0
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней   приб%
2015  147   137       0     0     0  2273  48.966
2016  139   121       0     0     0  2492  52.448
2017  140   131       0     0     0  1900  47.684
2018  141   124       0     0     0  1829  48.551
2019  145   139       0     0     0  2335  51.178
2020  129   120       0     0     0  2326  51.806
2021  142   128       0     0     0  1828  49.945
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0    137       0     0
2016            0        0    121       0     0
2017            0        0    131       0     0
2018            0        0    124       0     0
2019            0        0    139       0     0
2020            0        0    120       0     0
2021            0        0    128       0     0
```

Reference43 provenance: {}
Невалидных TR-интервалов: 0

Номинальный legacy scale 5.666666666666667; фактический баровый max вес,% 50.0; max сумма,% 100.0. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.
strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged

Шарп календарный 0.552; комиссия за весь период,% 2.25; корреляция с основой 0.46355612987156497; точное совпадение P/G/C False

raw; активных 15/17; доля без<30 (диагностика): 52.36666666666667

```
бумага  дней позиции  доля%
AFLT              15   53.3
ALRS              47     66
HYDR              24   37.5
IRAO              85   55.3
LKOH              27   40.7
LSRG              25     44
MGNT              41     61
MOEX               3   33.3
MTLR               0      0
MTSS              54   44.4
NVTK             172   52.3
OGKB              59   55.9
PHOR              38     50
RTKM              11   45.5
SBER             136   49.3
TATN              35   37.1
VTBR               0      0
```

Удалённые/ожидавшие фазы до аллокации. Все три фильтра решают на начале исходной фазы. Отказы относятся к году начала; ночной результат фактической позиции сохранён.
```
год   фаз  откл  задерж  ждут  тайм  дней   приб%
2015  147   137       0     0     0  2273  48.790
2016  139   121       0     0     0  2492  52.207
2017  140   131       0     0     0  1900  47.263
2018  141   124       0     0     0  1829  48.278
2019  145   139       0     0     0  2335  50.364
2020  129   120       0     0     0  2326  51.376
2021  142   128       0     0     0  1828  49.672
```

```
год   нет истории  invalid  порог  quotes  rate
2015            0        0    137       0     0
2016            0        0    121       0     0
2017            0        0    131       0     0
2018            0        0    124       0     0
2019            0        0    139       0     0
2020            0        0    120       0     0
2021            0        0    128       0     0
```

Reference43 provenance: {}
Невалидных TR-интервалов: 0

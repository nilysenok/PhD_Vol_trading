# CEL_KRUG47: разработка по 30.12.2021

Основные определения: исходные 17 бумаг, inactive0 и календарная доходность. Прежние столбцы по активным дням остаются диагностикой.
A: две равные книги C02 с фиксированными календарями наблюдённых сессий. B: три голоса, вход по кворуму, удержание до известного нуля. C: половина C02 и половина pullback.
К воротам допускается только dv. Raw/exd справочные. Исходный teacher C02 WPA504/p50/min20 и S3h сохранены.
Книги складываются до единственного cm, лага и комиссии. Номинальный scale17/3 фиксирован; желаемые и реально удержанные веса проверяются отдельно.
На unit-valid примерах одинаковые календари воспроизводят C02. Неопределённые денежные переходы прежнего C02 не копируются: обязательные отказы 44.1 показаны отдельно, без заявления о календарной alpha.
Состояния непрерывны от начала источника; дневной бар только собственный завершённый. На годе, половине или воротах нет перезапуска. UNKNOWN нужных денег или выхода блокирует всю точку, не заменяется нулевой прибылью.
Прежний floor S4x: 51.882352941176464; source SHA ea5732f413e2d250a633bec800afdc964a9b0adc44d28f186cc1337fd467eeb0
C02 только для сравнения: 52.57058823529411; SHA 337390cea7d0f4cbb70ce5d8b7cd741630cf2958ba3aa905087ef7dfb19c7821
Названо до проверки перекрытия с историей: {}
Без кандидата: {'G47A': 'no eligible nonduplicate original-mean17 candidate', 'G47B': 'no eligible nonduplicate original-mean17 candidate', 'G47C': 'no eligible nonduplicate original-mean17 candidate'}
Допуск по истории использует первые 127 открытий и отдельную численную проверку; резерв или none допустимы.


Объявлено 24; попыток 24; сохранено реальных 24; blocked 0.
UNKNOWN семейства не допускаются; K отсутствующего соседа не заменяется нулём.
{"G47A": {"blocked_names": [], "completed_names": ["S4-H4-p40-m3-L-f0+stcal6e1+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv", "S4-H4-p40-m3-L-f0+stcal6e2+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv", "S4-H4-p40-m3-L-f0+stcal11e1+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv", "S4-H4-p40-m3-L-f0+stcal11e2+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv", "S4-H4-p40-m3-L-f0+stcal6e1+mf100e50+hDN50+ch126a63wpa504p50top3wS50", "S4-H4-p40-m3-L-f0+stcal6e2+mf100e50+hDN50+ch126a63wpa504p50top3wS50", "S4-H4-p40-m3-L-f0+stcal11e1+mf100e50+hDN50+ch126a63wpa504p50top3wS50", "S4-H4-p40-m3-L-f0+stcal11e2+mf100e50+hDN50+ch126a63wpa504p50top3wS50"], "status": "complete"}, "G47B": {"blocked_names": [], "completed_names": ["S4-H4-p40-m3-L-f0+v3dn10q2+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv", "S4-H4-p40-m3-L-f0+v3dn10q3+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv", "S4-H4-p40-m3-L-f0+v3dn20q2+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv", "S4-H4-p40-m3-L-f0+v3dn20q3+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv", "S4-H4-p40-m3-L-f0+v3dn10q2+mf100e50+hDN50+ch126a63wpa504p50top3wS50", "S4-H4-p40-m3-L-f0+v3dn10q3+mf100e50+hDN50+ch126a63wpa504p50top3wS50", "S4-H4-p40-m3-L-f0+v3dn20q2+mf100e50+hDN50+ch126a63wpa504p50top3wS50", "S4-H4-p40-m3-L-f0+v3dn20q3+mf100e50+hDN50+ch126a63wpa504p50top3wS50"], "status": "complete"}, "G47C": {"blocked_names": [], "completed_names": ["S4-H4-p40-m3-L-f0+pb2t1b50+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv", "S4-H4-p40-m3-L-f0+pb2t3b50+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv", "S4-H4-p40-m3-L-f0+pb3t1b50+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv", "S4-H4-p40-m3-L-f0+pb3t3b50+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv", "S4-H4-p40-m3-L-f0+pb2t1b50+mf100e50+hDN50+ch126a63wpa504p50top3wS50", "S4-H4-p40-m3-L-f0+pb2t3b50+mf100e50+hDN50+ch126a63wpa504p50top3wS50", "S4-H4-p40-m3-L-f0+pb3t1b50+mf100e50+hDN50+ch126a63wpa504p50top3wS50", "S4-H4-p40-m3-L-f0+pb3t3b50+mf100e50+hDN50+ch126a63wpa504p50top3wS50"], "status": "complete"}}
- G47A01: `S4-H4-p40-m3-L-f0+stcal6e1+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv`
- G47A02: `S4-H4-p40-m3-L-f0+stcal6e2+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv`
- G47A03: `S4-H4-p40-m3-L-f0+stcal11e1+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv`
- G47A04: `S4-H4-p40-m3-L-f0+stcal11e2+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv`
- G47B01: `S4-H4-p40-m3-L-f0+v3dn10q2+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv`
- G47B02: `S4-H4-p40-m3-L-f0+v3dn10q3+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv`
- G47B03: `S4-H4-p40-m3-L-f0+v3dn20q2+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv`
- G47B04: `S4-H4-p40-m3-L-f0+v3dn20q3+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv`
- G47C01: `S4-H4-p40-m3-L-f0+pb2t1b50+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv`
- G47C02: `S4-H4-p40-m3-L-f0+pb2t3b50+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv`
- G47C03: `S4-H4-p40-m3-L-f0+pb3t1b50+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv`
- G47C04: `S4-H4-p40-m3-L-f0+pb3t3b50+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv`

## G47A two C02 calendars

### G47A01

```
metric               dv       raw
Sharpe            0.888     0.562
ret.cal%        17.1946   12.6777
exposure%       56.0588   55.7412
trades/y        9.42573   9.37278
DD%            -16.4824  -18.4424
orig17%              51   50.3941
active%              51   50.3941
half1              0.86     0.771
half2             0.971     0.207
next              0.907      0.58
port.DD%         -16.24    -12.61
orig.measure%   3.47826    38.913
orig.K%         2.33514   25.1087
next.ret.cal%   17.5059   12.9813
```

Допуск: False; Sharpe whole/halves; orig17 below control

dv; scale 5.666666666666667; books 2; live union 6; live per book [3, 3]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.44048  0.44048
2        3       84  0.46032  0.42857
```
Commission% 9.064583333333335; base correlation 0.885268004881056; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 51.0
```
ticker  live.days  orig.WR%
AFLT          326      54.3
ALRS          263      52.9
HYDR          102        50
IRAO          137      50.4
LKOH          326      51.8
LSRG          198        51
MGNT           83      45.8
MOEX          180      47.2
MTLR           81      55.6
MTSS          208      48.1
NVTK          383      51.2
OGKB          234      52.6
PHOR          323      50.8
RTKM          154      51.3
SBER          365      52.1
TATN          349      53.3
VTBR          140      48.6
```
Причины состояний: {}
Бары, снятые unit-маской фазы: {"core": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book  year  phase  days  new  lost
core  2015    147  2408    0     0
core  2016    139  2669    0     0
core  2017    140  2051    0     0
core  2018    141  2094    0     0
core  2019    145  2400    0     0
core  2020    129  2389    0     0
core  2021    142  2036    0     0
```

raw; scale 5.666666666666667; books 2; live union 6; live per book [3, 3]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.43254  0.46429
2        3       84  0.45635  0.45238
```
Commission% 8.981250000000001; base correlation 0.8705498520148732; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 50.39411764705883
```
ticker  live.days  orig.WR%
AFLT          326      53.7
ALRS          263      52.9
HYDR           76      51.3
IRAO          137      50.4
LKOH          326      51.2
LSRG          198      50.5
MGNT           83      44.6
MOEX          154      44.2
MTLR           81      55.6
MTSS          202        47
NVTK          383      50.7
OGKB          234      51.7
PHOR          323      49.8
RTKM          154        50
SBER          365      51.5
TATN          349        53
VTBR          140      48.6
```
Причины состояний: {}
Бары, снятые unit-маской фазы: {"core": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book  year  phase  days  new  lost
core  2015    147  2408    0     0
core  2016    139  2669    0     0
core  2017    140  2051    0     0
core  2018    141  2094    0     0
core  2019    145  2400    0     0
core  2020    129  2389    0     0
core  2021    142  2036    0     0
```
### G47A02

```
metric               dv      raw
Sharpe            0.928    0.628
ret.cal%        17.4076  13.3366
exposure%       53.3176  53.2353
trades/y        9.07271  9.03152
DD%            -15.6324   -17.81
orig17%         51.1647  50.6941
active%         51.1647  50.6941
half1             0.977    0.885
half2             0.881    0.162
next              0.939    0.639
port.DD%         -16.45   -15.28
orig.measure%   1.98332  31.7391
orig.K%         2.52295  25.3261
next.ret.cal%   17.5818  13.5073
```

Допуск: False; Sharpe whole/halves; orig17 below control

dv; scale 5.666666666666667; books 2; live union 6; live per book [3, 3]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.44048  0.44048
2        3       42  0.57937  0.45238
```
Commission% 8.233333333333334; base correlation 0.8862183482415783; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 51.16470588235295
```
ticker  live.days  orig.WR%
AFLT          323      55.1
ALRS          349      51.6
HYDR           75      53.3
IRAO          139      49.6
LKOH          352      51.4
LSRG          210      51.4
MGNT           68      44.1
MOEX          140      47.9
MTLR           94      55.3
MTSS          209      50.7
NVTK          387      51.7
OGKB          250      51.2
PHOR          346        52
RTKM          163      53.4
SBER          307      49.2
TATN          298      53.4
VTBR          163      48.5
```
Причины состояний: {}
Бары, снятые unit-маской фазы: {"core": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book  year  phase  days  new  lost
core  2015    147  2408    0     0
core  2016    139  2669    0     0
core  2017    140  2051    0     0
core  2018    141  2094    0     0
core  2019    145  2400    0     0
core  2020    129  2389    0     0
core  2021    142  2036    0     0
```

raw; scale 5.666666666666667; books 2; live union 6; live per book [3, 3]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.43254  0.46429
2        3       42  0.57937  0.45238
```
Commission% 8.179166666666667; base correlation 0.873843892371693; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 50.69411764705882
```
ticker  live.days  orig.WR%
AFLT          323      54.5
ALRS          349      51.6
HYDR           60      53.3
IRAO          139      49.6
LKOH          352      50.9
LSRG          210        51
MGNT           68      44.1
MOEX          135      46.7
MTLR           94      55.3
MTSS          209      49.3
NVTK          387      51.2
OGKB          250      50.4
PHOR          346      51.4
RTKM          163      52.1
SBER          307      48.9
TATN          298        53
VTBR          163      48.5
```
Причины состояний: {}
Бары, снятые unit-маской фазы: {"core": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book  year  phase  days  new  lost
core  2015    147  2408    0     0
core  2016    139  2669    0     0
core  2017    140  2051    0     0
core  2018    141  2094    0     0
core  2019    145  2400    0     0
core  2020    129  2389    0     0
core  2021    142  2036    0     0
```
### G47A03

```
metric               dv       raw
Sharpe             1.17     0.877
ret.cal%        21.8427   17.7071
exposure%       56.5765   56.1588
trades/y        9.39631   9.26098
DD%            -16.1812  -17.2835
orig17%         51.3941   51.0706
active%         51.3941   51.0706
half1             1.061     0.989
half2             1.442     0.702
next              1.203     0.909
port.DD%         -11.31    -10.39
orig.measure%   1.54384   4.67391
orig.K%         2.37646   16.3043
next.ret.cal%   22.3517   18.2054
```

Допуск: False; orig17 below control

dv; scale 5.666666666666667; books 2; live union 6; live per book [3, 3]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.44048  0.44048
2        3       84   0.4246  0.44048
```
Commission% 8.822916666666666; base correlation 0.8964923731336646; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 51.39411764705883
```
ticker  live.days  orig.WR%
AFLT          295      52.9
ALRS          341      54.8
HYDR           84      51.2
IRAO          133      51.9
LKOH          329      52.9
LSRG          183      51.4
MGNT          134      46.3
MOEX          187      50.8
MTLR           84      58.3
MTSS          247      46.6
NVTK          403      51.9
OGKB          236      51.7
PHOR          397      51.6
RTKM          171      48.5
SBER          360      47.5
TATN          292      53.8
VTBR          124      51.6
```
Причины состояний: {}
Бары, снятые unit-маской фазы: {"core": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book  year  phase  days  new  lost
core  2015    147  2408    0     0
core  2016    139  2669    0     0
core  2017    140  2051    0     0
core  2018    141  2094    0     0
core  2019    145  2400    0     0
core  2020    129  2389    0     0
core  2021    142  2036    0     0
```

raw; scale 5.666666666666667; books 2; live union 6; live per book [3, 3]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.43254  0.46429
2        3       84  0.41667  0.45238
```
Commission% 8.70625; base correlation 0.8848312925949249; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 51.07058823529411
```
ticker  live.days  orig.WR%
AFLT          295      52.2
ALRS          341      54.8
HYDR           69      50.7
IRAO          133      51.9
LKOH          329      52.6
LSRG          183      51.4
MGNT          119      47.9
MOEX          179      50.3
MTLR           84      58.3
MTSS          228      45.2
NVTK          403      51.4
OGKB          236      50.8
PHOR          397      51.1
RTKM          171      47.4
SBER          360      47.2
TATN          292      53.4
VTBR          124      51.6
```
Причины состояний: {}
Бары, снятые unit-маской фазы: {"core": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book  year  phase  days  new  lost
core  2015    147  2408    0     0
core  2016    139  2669    0     0
core  2017    140  2051    0     0
core  2018    141  2094    0     0
core  2019    145  2400    0     0
core  2020    129  2389    0     0
core  2021    142  2036    0     0
```
### G47A04

```
metric               dv       raw
Sharpe            1.155     0.871
ret.cal%        20.5224   16.6892
exposure%       55.0059   54.3882
trades/y        9.28452   9.13154
DD%            -14.7671  -16.3076
orig17%            51.1   50.6588
active%            51.1   50.6588
half1             0.998     0.914
half2             1.494     0.822
next              1.174      0.89
port.DD%         -12.45    -11.77
orig.measure%   2.10728   5.32609
orig.K%         1.87815    13.913
next.ret.cal%   20.8154   16.9716
```

Допуск: False; orig17 below control

dv; scale 5.666666666666667; books 2; live union 6; live per book [3, 3]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.44048  0.44048
2        3       42  0.53175  0.40476
```
Commission% 8.389583333333334; base correlation 0.8790014059672816; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 51.09999999999999
```
ticker  live.days  orig.WR%
AFLT          283      52.7
ALRS          371      53.6
HYDR           78      51.3
IRAO          136      50.7
LKOH          342      52.3
LSRG          189      51.9
MGNT          117      45.3
MOEX          151      49.7
MTLR           94      55.3
MTSS          240      48.3
NVTK          427      51.5
OGKB          257      51.4
PHOR          441      50.8
RTKM          124      52.4
SBER          389      48.8
TATN          279      53.8
VTBR          141      48.9
```
Причины состояний: {}
Бары, снятые unit-маской фазы: {"core": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book  year  phase  days  new  lost
core  2015    147  2408    0     0
core  2016    139  2669    0     0
core  2017    140  2051    0     0
core  2018    141  2094    0     0
core  2019    145  2400    0     0
core  2020    129  2389    0     0
core  2021    142  2036    0     0
```

raw; scale 5.666666666666667; books 2; live union 6; live per book [3, 3]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.43254  0.46429
2        3       42  0.51587  0.42857
```
Commission% 8.239583333333334; base correlation 0.8694559062729026; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 50.65882352941176
```
ticker  live.days  orig.WR%
AFLT          283      51.9
ALRS          371      53.6
HYDR           63      50.8
IRAO          136      50.7
LKOH          342      51.8
LSRG          189      51.3
MGNT           85      45.9
MOEX          143        49
MTLR           94      55.3
MTSS          216      47.2
NVTK          427      51.1
OGKB          257      50.6
PHOR          441      50.3
RTKM          124      50.8
SBER          389      48.6
TATN          279      53.4
VTBR          141      48.9
```
Причины состояний: {}
Бары, снятые unit-маской фазы: {"core": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book  year  phase  days  new  lost
core  2015    147  2408    0     0
core  2016    139  2669    0     0
core  2017    140  2051    0     0
core  2018    141  2094    0     0
core  2019    145  2400    0     0
core  2020    129  2389    0     0
core  2021    142  2036    0     0
```

## G47B three voters

### G47B01

```
metric               dv       raw
Sharpe            0.948     0.674
ret.cal%        21.7351   17.1822
exposure%       64.6235   64.4471
trades/y        8.54905   8.46668
DD%            -21.5506  -23.4865
orig17%         52.6294   52.3882
active%         52.6294   52.3882
half1              1.08     0.979
half2             0.741     0.144
next              0.951     0.678
port.DD%         -21.49    -25.73
orig.measure%         0   26.7391
orig.K%               0   28.3696
next.ret.cal%    21.788   17.2476
```

Допуск: False; Sharpe whole/halves

dv; scale 5.666666666666667; books 1; live union 3; live per book [3]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.44048  0.44048
```
Commission% 7.066666666666667; base correlation 0.8578128275902804; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 52.62941176470588
```
ticker  live.days  orig.WR%
AFLT          336      51.8
ALRS          203      55.7
HYDR           63      57.1
IRAO          136      49.3
LKOH          320      54.7
LSRG          168      49.4
MGNT           69      49.3
MOEX          137      53.3
MTLR           63      55.6
MTSS          203      52.2
NVTK          411      52.3
OGKB          206      56.3
PHOR          281      53.7
RTKM          150      49.3
SBER          321      52.6
TATN          299      53.2
VTBR          131      48.9
```
Причины состояний: {"AFLT": {"below_quorum": 2231, "entry": 43, "exit": 43, "hold": 3409}, "ALRS": {"below_quorum": 1963, "entry": 51, "exit": 50, "hold": 3662}, "HYDR": {"below_quorum": 2194, "entry": 49, "exit": 48, "hold": 3435}, "IRAO": {"below_quorum": 1850, "entry": 49, "exit": 49, "hold": 3724}, "LKOH": {"below_quorum": 1750, "entry": 54, "exit": 53, "hold": 3869}, "LSRG": {"below_quorum": 2075, "entry": 43, "exit": 42, "hold": 3528}, "MGNT": {"below_quorum": 2174, "entry": 53, "exit": 53, "hold": 3446}, "MOEX": {"below_quorum": 1844, "entry": 52, "exit": 51, "hold": 3779}, "MTLR": {"below_quorum": 2353, "entry": 51, "exit": 50, "hold": 3272}, "MTSS": {"below_quorum": 1824, "entry": 43, "exit": 42, "hold": 3790}, "NVTK": {"below_quorum": 1612, "entry": 52, "exit": 51, "hold": 4011}, "OGKB": {"below_quorum": 1947, "entry": 42, "exit": 41, "hold": 3693}, "PHOR": {"below_quorum": 1637, "entry": 35, "exit": 34, "hold": 4004}, "RTKM": {"below_quorum": 2031, "entry": 43, "exit": 42, "hold": 3609}, "SBER": {"below_quorum": 1845, "entry": 53, "exit": 53, "hold": 3775}, "TATN": {"below_quorum": 1814, "entry": 57, "exit": 56, "hold": 3799}, "VTBR": {"below_quorum": 2298, "entry": 46, "exit": 45, "hold": 3337}}
Бары, снятые unit-маской фазы: {"votes": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book   year  phase  days  new  lost
votes  2015    116  2812  404     0
votes  2016     92  3303  634     0
votes  2017    115  2635  584     0
votes  2018    117  2570  476     0
votes  2019    112  2989  589     0
votes  2020     95  2953  564     0
votes  2021    104  2702  666     0
```
Три голоса: число own H4 баров; неизвестность отдельно.
```
ticker    ST    H1     D  Dunk
AFLT    2682  2919  2901     0
ALRS    2985  3116  3117     0
HYDR    2842  2817  2568     0
IRAO    2816  2805  3048    42
LKOH    2892  3087  3315     0
LSRG    2913  2825  2912     0
MGNT    2798  2947  2900     0
MOEX    2780  2990  3273     0
MTLR    2449  2586  2499     0
MTSS    3024  3056  3291     0
NVTK    3203  3027  3408     0
OGKB    2829  2842  2837     0
PHOR    3061  3133  3578     0
RTKM    2800  2902  3024     0
SBER    2999  3032  3249     0
TATN    3124  3166  3165     0
VTBR    2447  2747  2700     0
```

raw; scale 5.666666666666667; books 1; live union 3; live per book [3]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.43254  0.46429
```
Commission% 6.958333333333333; base correlation 0.846783701003508; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 52.388235294117635
```
ticker  live.days  orig.WR%
AFLT          336      50.9
ALRS          203      55.7
HYDR           48      58.3
IRAO          136      49.3
LKOH          320      54.4
LSRG          168      48.8
MGNT           69      49.3
MOEX          128      52.3
MTLR           63      55.6
MTSS          185      51.9
NVTK          411      51.8
OGKB          206      55.3
PHOR          281      53.7
RTKM          150      49.3
SBER          321      52.3
TATN          299      52.8
VTBR          131      48.9
```
Причины состояний: {"AFLT": {"below_quorum": 2231, "entry": 43, "exit": 43, "hold": 3409}, "ALRS": {"below_quorum": 1963, "entry": 51, "exit": 50, "hold": 3662}, "HYDR": {"below_quorum": 2194, "entry": 49, "exit": 48, "hold": 3435}, "IRAO": {"below_quorum": 1850, "entry": 49, "exit": 49, "hold": 3724}, "LKOH": {"below_quorum": 1750, "entry": 54, "exit": 53, "hold": 3869}, "LSRG": {"below_quorum": 2075, "entry": 43, "exit": 42, "hold": 3528}, "MGNT": {"below_quorum": 2174, "entry": 53, "exit": 53, "hold": 3446}, "MOEX": {"below_quorum": 1844, "entry": 52, "exit": 51, "hold": 3779}, "MTLR": {"below_quorum": 2353, "entry": 51, "exit": 50, "hold": 3272}, "MTSS": {"below_quorum": 1824, "entry": 43, "exit": 42, "hold": 3790}, "NVTK": {"below_quorum": 1612, "entry": 52, "exit": 51, "hold": 4011}, "OGKB": {"below_quorum": 1947, "entry": 42, "exit": 41, "hold": 3693}, "PHOR": {"below_quorum": 1637, "entry": 35, "exit": 34, "hold": 4004}, "RTKM": {"below_quorum": 2031, "entry": 43, "exit": 42, "hold": 3609}, "SBER": {"below_quorum": 1845, "entry": 53, "exit": 53, "hold": 3775}, "TATN": {"below_quorum": 1814, "entry": 57, "exit": 56, "hold": 3799}, "VTBR": {"below_quorum": 2298, "entry": 46, "exit": 45, "hold": 3337}}
Бары, снятые unit-маской фазы: {"votes": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book   year  phase  days  new  lost
votes  2015    116  2812  404     0
votes  2016     92  3303  634     0
votes  2017    115  2635  584     0
votes  2018    117  2570  476     0
votes  2019    112  2989  589     0
votes  2020     95  2953  564     0
votes  2021    104  2702  666     0
```
Три голоса: число own H4 баров; неизвестность отдельно.
```
ticker    ST    H1     D  Dunk
AFLT    2682  2919  2901     0
ALRS    2985  3116  3117     0
HYDR    2842  2817  2568     0
IRAO    2816  2805  3048    42
LKOH    2892  3087  3315     0
LSRG    2913  2825  2912     0
MGNT    2798  2947  2900     0
MOEX    2780  2990  3273     0
MTLR    2449  2586  2499     0
MTSS    3024  3056  3291     0
NVTK    3203  3027  3408     0
OGKB    2829  2842  2837     0
PHOR    3061  3133  3578     0
RTKM    2800  2902  3024     0
SBER    2999  3032  3249     0
TATN    3124  3166  3165     0
VTBR    2447  2747  2700     0
```
### G47B02

```
metric               dv       raw
Sharpe            0.922     0.647
ret.cal%        21.2497   16.6551
exposure%       64.6353   64.5118
trades/y        7.70768   7.64884
DD%            -21.1788  -23.0982
orig17%         52.2882      52.1
active%         52.2882      52.1
half1             0.939     0.828
half2             0.918     0.349
next              0.923     0.648
port.DD%         -22.05    -27.12
orig.measure%         0   29.6739
orig.K%         1.19565   31.0507
next.ret.cal%   21.2638    16.678
```

Допуск: False; Sharpe whole/halves

dv; scale 5.666666666666667; books 1; live union 3; live per book [3]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.44048  0.44048
```
Commission% 6.270833333333334; base correlation 0.8192557920737992; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 52.28823529411765
```
ticker  live.days  orig.WR%
AFLT          317      51.7
ALRS          192      56.2
HYDR           53      58.5
IRAO           90      47.8
LKOH          292      54.5
LSRG          167      49.7
MGNT           63        46
MOEX          128      53.1
MTLR           61      57.4
MTSS          191      50.8
NVTK          384      51.6
OGKB          191      57.1
PHOR          266      52.6
RTKM          134        50
SBER          314      52.9
TATN          276      53.6
VTBR          108      45.4
```
Причины состояний: {"AFLT": {"below_quorum": 2800, "entry": 34, "exit": 34, "hold": 2858}, "ALRS": {"below_quorum": 2599, "entry": 37, "exit": 36, "hold": 3054}, "HYDR": {"below_quorum": 3125, "entry": 35, "exit": 35, "hold": 2531}, "IRAO": {"below_quorum": 2552, "entry": 41, "exit": 41, "hold": 3027, "unknown_entry": 11}, "LKOH": {"below_quorum": 2370, "entry": 35, "exit": 35, "hold": 3286}, "LSRG": {"below_quorum": 2744, "entry": 32, "exit": 32, "hold": 2880}, "MGNT": {"below_quorum": 2785, "entry": 45, "exit": 45, "hold": 2851}, "MOEX": {"below_quorum": 2484, "entry": 39, "exit": 39, "hold": 3164}, "MTLR": {"below_quorum": 3203, "entry": 30, "exit": 29, "hold": 2464}, "MTSS": {"below_quorum": 2352, "entry": 35, "exit": 34, "hold": 3278}, "NVTK": {"below_quorum": 2268, "entry": 42, "exit": 42, "hold": 3374}, "OGKB": {"below_quorum": 2852, "entry": 28, "exit": 27, "hold": 2816}, "PHOR": {"below_quorum": 2156, "entry": 29, "exit": 28, "hold": 3497}, "RTKM": {"below_quorum": 2665, "entry": 32, "exit": 32, "hold": 2996}, "SBER": {"below_quorum": 2441, "entry": 37, "exit": 37, "hold": 3211}, "TATN": {"below_quorum": 2540, "entry": 42, "exit": 41, "hold": 3103}, "VTBR": {"below_quorum": 2964, "entry": 36, "exit": 35, "hold": 2691}}
Бары, снятые unit-маской фазы: {"votes": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book   year  phase  days  new  lost
votes  2015     83  2163  391   636
votes  2016     71  2832  634   471
votes  2017     82  2101  577   527
votes  2018     83  2056  459   497
votes  2019     95  2487  583   496
votes  2020     74  2414  542   517
votes  2021     81  2282  666   420
```
Три голоса: число own H4 баров; неизвестность отдельно.
```
ticker    ST    H1     D  Dunk
AFLT    2682  2919  2901     0
ALRS    2985  3116  3117     0
HYDR    2842  2817  2568     0
IRAO    2816  2805  3048    42
LKOH    2892  3087  3315     0
LSRG    2913  2825  2912     0
MGNT    2798  2947  2900     0
MOEX    2780  2990  3273     0
MTLR    2449  2586  2499     0
MTSS    3024  3056  3291     0
NVTK    3203  3027  3408     0
OGKB    2829  2842  2837     0
PHOR    3061  3133  3578     0
RTKM    2800  2902  3024     0
SBER    2999  3032  3249     0
TATN    3124  3166  3165     0
VTBR    2447  2747  2700     0
```

raw; scale 5.666666666666667; books 1; live union 3; live per book [3]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.43254  0.46429
```
Commission% 6.195833333333334; base correlation 0.8090947208963553; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 52.1
```
ticker  live.days  orig.WR%
AFLT          317      51.1
ALRS          192      56.2
HYDR           38      60.5
IRAO           90      47.8
LKOH          292      54.1
LSRG          167      49.1
MGNT           63        46
MOEX          119      52.1
MTLR           61      57.4
MTSS          178      50.6
NVTK          384        51
OGKB          191        56
PHOR          266      52.6
RTKM          134        50
SBER          314      52.5
TATN          276      53.3
VTBR          108      45.4
```
Причины состояний: {"AFLT": {"below_quorum": 2800, "entry": 34, "exit": 34, "hold": 2858}, "ALRS": {"below_quorum": 2599, "entry": 37, "exit": 36, "hold": 3054}, "HYDR": {"below_quorum": 3125, "entry": 35, "exit": 35, "hold": 2531}, "IRAO": {"below_quorum": 2552, "entry": 41, "exit": 41, "hold": 3027, "unknown_entry": 11}, "LKOH": {"below_quorum": 2370, "entry": 35, "exit": 35, "hold": 3286}, "LSRG": {"below_quorum": 2744, "entry": 32, "exit": 32, "hold": 2880}, "MGNT": {"below_quorum": 2785, "entry": 45, "exit": 45, "hold": 2851}, "MOEX": {"below_quorum": 2484, "entry": 39, "exit": 39, "hold": 3164}, "MTLR": {"below_quorum": 3203, "entry": 30, "exit": 29, "hold": 2464}, "MTSS": {"below_quorum": 2352, "entry": 35, "exit": 34, "hold": 3278}, "NVTK": {"below_quorum": 2268, "entry": 42, "exit": 42, "hold": 3374}, "OGKB": {"below_quorum": 2852, "entry": 28, "exit": 27, "hold": 2816}, "PHOR": {"below_quorum": 2156, "entry": 29, "exit": 28, "hold": 3497}, "RTKM": {"below_quorum": 2665, "entry": 32, "exit": 32, "hold": 2996}, "SBER": {"below_quorum": 2441, "entry": 37, "exit": 37, "hold": 3211}, "TATN": {"below_quorum": 2540, "entry": 42, "exit": 41, "hold": 3103}, "VTBR": {"below_quorum": 2964, "entry": 36, "exit": 35, "hold": 2691}}
Бары, снятые unit-маской фазы: {"votes": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book   year  phase  days  new  lost
votes  2015     83  2163  391   636
votes  2016     71  2832  634   471
votes  2017     82  2101  577   527
votes  2018     83  2056  459   497
votes  2019     95  2487  583   496
votes  2020     74  2414  542   517
votes  2021     81  2282  666   420
```
Три голоса: число own H4 баров; неизвестность отдельно.
```
ticker    ST    H1     D  Dunk
AFLT    2682  2919  2901     0
ALRS    2985  3116  3117     0
HYDR    2842  2817  2568     0
IRAO    2816  2805  3048    42
LKOH    2892  3087  3315     0
LSRG    2913  2825  2912     0
MGNT    2798  2947  2900     0
MOEX    2780  2990  3273     0
MTLR    2449  2586  2499     0
MTSS    3024  3056  3291     0
NVTK    3203  3027  3408     0
OGKB    2829  2842  2837     0
PHOR    3061  3133  3578     0
RTKM    2800  2902  3024     0
SBER    2999  3032  3249     0
TATN    3124  3166  3165     0
VTBR    2447  2747  2700     0
```
### G47B03

```
metric               dv       raw
Sharpe            0.955     0.656
ret.cal%        21.6345   16.8792
exposure%       69.2235   68.9588
trades/y        6.70745   6.62508
DD%            -21.3412  -23.3165
orig17%         52.4941   52.3706
active%         52.4941   52.3706
half1             1.085     0.961
half2             0.751     0.148
next              0.952     0.655
port.DD%         -20.56    -25.18
orig.measure%         0   28.6957
orig.K%         1.19565   30.7246
next.ret.cal%   21.6009   16.8539
```

Допуск: False; Sharpe whole/halves

dv; scale 5.666666666666667; books 1; live union 3; live per book [3]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.44048  0.44048
```
Commission% 5.629166666666667; base correlation 0.8120990620521134; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 52.49411764705882
```
ticker  live.days  orig.WR%
AFLT          369      50.1
ALRS          226      54.9
HYDR           73      57.5
IRAO          165      56.4
LKOH          365      54.2
LSRG          174      49.4
MGNT           77      49.4
MOEX          176      48.3
MTLR           63      55.6
MTSS          214      51.4
NVTK          440      53.4
OGKB          234      55.1
PHOR          310      53.2
RTKM          197      50.3
SBER          364      53.3
TATN          336      51.8
VTBR          162      48.1
```
Причины состояний: {"AFLT": {"below_quorum": 1695, "entry": 38, "exit": 38, "hold": 3955}, "ALRS": {"below_quorum": 1717, "entry": 46, "exit": 45, "hold": 3918}, "HYDR": {"below_quorum": 1725, "entry": 38, "exit": 37, "hold": 3926}, "IRAO": {"below_quorum": 1542, "entry": 39, "exit": 39, "hold": 4052}, "LKOH": {"below_quorum": 1459, "entry": 40, "exit": 39, "hold": 4188}, "LSRG": {"below_quorum": 1948, "entry": 37, "exit": 36, "hold": 3667}, "MGNT": {"below_quorum": 1870, "entry": 41, "exit": 41, "hold": 3774}, "MOEX": {"below_quorum": 1384, "entry": 37, "exit": 36, "hold": 4269}, "MTLR": {"below_quorum": 2021, "entry": 45, "exit": 44, "hold": 3616}, "MTSS": {"below_quorum": 1629, "entry": 34, "exit": 33, "hold": 4003}, "NVTK": {"below_quorum": 1274, "entry": 36, "exit": 35, "hold": 4381}, "OGKB": {"below_quorum": 1705, "entry": 41, "exit": 40, "hold": 3937}, "PHOR": {"below_quorum": 1501, "entry": 30, "exit": 29, "hold": 4150}, "RTKM": {"below_quorum": 1762, "entry": 38, "exit": 37, "hold": 3888}, "SBER": {"below_quorum": 1266, "entry": 35, "exit": 35, "hold": 4390}, "TATN": {"below_quorum": 1406, "entry": 46, "exit": 45, "hold": 4229}, "VTBR": {"below_quorum": 1860, "entry": 40, "exit": 39, "hold": 3787}}
Бары, снятые unit-маской фазы: {"votes": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book   year  phase  days  new  lost
votes  2015     97  3083  675     0
votes  2016     63  3522  853     0
votes  2017     96  2801  750     0
votes  2018     96  2813  719     0
votes  2019     82  3385  985     0
votes  2020     80  3259  870     0
votes  2021     91  3011  975     0
```
Три голоса: число own H4 баров; неизвестность отдельно.
```
ticker    ST    H1     D  Dunk
AFLT    2682  2919  3033     0
ALRS    2985  3116  2829     0
HYDR    2842  2817  2895     0
IRAO    2816  2805  3123    90
LKOH    2892  3087  3591     0
LSRG    2913  2825  2745     0
MGNT    2798  2947  2789     0
MOEX    2780  2990  3531     0
MTLR    2449  2586  2469     0
MTSS    3024  3056  3195     0
NVTK    3203  3027  3471     0
OGKB    2829  2842  2628     0
PHOR    3061  3133  3307     0
RTKM    2800  2902  2886     0
SBER    2999  3032  3711     0
TATN    3124  3166  3216     0
VTBR    2447  2747  2862     0
```

raw; scale 5.666666666666667; books 1; live union 3; live per book [3]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.43254  0.46429
```
Commission% 5.554166666666667; base correlation 0.8002428721924465; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 52.370588235294115
```
ticker  live.days  orig.WR%
AFLT          369      49.9
ALRS          226      54.9
HYDR           50        58
IRAO          165      55.8
LKOH          365      53.7
LSRG          174      48.9
MGNT           77      49.4
MOEX          156      48.7
MTLR           63      55.6
MTSS          196        52
NVTK          440        53
OGKB          234      54.3
PHOR          310      53.2
RTKM          197      50.3
SBER          364        53
TATN          336      51.5
VTBR          162      48.1
```
Причины состояний: {"AFLT": {"below_quorum": 1695, "entry": 38, "exit": 38, "hold": 3955}, "ALRS": {"below_quorum": 1717, "entry": 46, "exit": 45, "hold": 3918}, "HYDR": {"below_quorum": 1725, "entry": 38, "exit": 37, "hold": 3926}, "IRAO": {"below_quorum": 1542, "entry": 39, "exit": 39, "hold": 4052}, "LKOH": {"below_quorum": 1459, "entry": 40, "exit": 39, "hold": 4188}, "LSRG": {"below_quorum": 1948, "entry": 37, "exit": 36, "hold": 3667}, "MGNT": {"below_quorum": 1870, "entry": 41, "exit": 41, "hold": 3774}, "MOEX": {"below_quorum": 1384, "entry": 37, "exit": 36, "hold": 4269}, "MTLR": {"below_quorum": 2021, "entry": 45, "exit": 44, "hold": 3616}, "MTSS": {"below_quorum": 1629, "entry": 34, "exit": 33, "hold": 4003}, "NVTK": {"below_quorum": 1274, "entry": 36, "exit": 35, "hold": 4381}, "OGKB": {"below_quorum": 1705, "entry": 41, "exit": 40, "hold": 3937}, "PHOR": {"below_quorum": 1501, "entry": 30, "exit": 29, "hold": 4150}, "RTKM": {"below_quorum": 1762, "entry": 38, "exit": 37, "hold": 3888}, "SBER": {"below_quorum": 1266, "entry": 35, "exit": 35, "hold": 4390}, "TATN": {"below_quorum": 1406, "entry": 46, "exit": 45, "hold": 4229}, "VTBR": {"below_quorum": 1860, "entry": 40, "exit": 39, "hold": 3787}}
Бары, снятые unit-маской фазы: {"votes": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book   year  phase  days  new  lost
votes  2015     97  3083  675     0
votes  2016     63  3522  853     0
votes  2017     96  2801  750     0
votes  2018     96  2813  719     0
votes  2019     82  3385  985     0
votes  2020     80  3259  870     0
votes  2021     91  3011  975     0
```
Три голоса: число own H4 баров; неизвестность отдельно.
```
ticker    ST    H1     D  Dunk
AFLT    2682  2919  3033     0
ALRS    2985  3116  2829     0
HYDR    2842  2817  2895     0
IRAO    2816  2805  3123    90
LKOH    2892  3087  3591     0
LSRG    2913  2825  2745     0
MGNT    2798  2947  2789     0
MOEX    2780  2990  3531     0
MTLR    2449  2586  2469     0
MTSS    3024  3056  3195     0
NVTK    3203  3027  3471     0
OGKB    2829  2842  2628     0
PHOR    3061  3133  3307     0
RTKM    2800  2902  2886     0
SBER    2999  3032  3711     0
TATN    3124  3166  3216     0
VTBR    2447  2747  2862     0
```
### G47B04

```
metric               dv       raw
Sharpe            0.887     0.582
ret.cal%        21.2932   16.1567
exposure%       71.5059   71.2059
trades/y        6.01905   5.97198
DD%            -24.4135  -26.5171
orig17%         52.1765   51.8647
active%         52.1765   51.8647
half1             0.916     0.769
half2              0.85     0.289
next              0.884      0.58
port.DD%         -24.45    -28.61
orig.measure%   3.58696   36.7391
orig.K%         1.19565   31.7029
next.ret.cal%   21.2485   16.1244
```

Допуск: False; Sharpe whole/halves

dv; scale 5.666666666666667; books 1; live union 3; live per book [3]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.44048  0.44048
```
Commission% 5.050000000000001; base correlation 0.7724617977087822; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 52.17647058823529
```
ticker  live.days  orig.WR%
AFLT          342      48.5
ALRS          203      54.7
HYDR           40        55
IRAO          145      55.9
LKOH          358      54.2
LSRG          171      49.1
MGNT           74        50
MOEX          155      47.7
MTLR           61      57.4
MTSS          204        51
NVTK          380      53.4
OGKB          219      55.7
PHOR          296      52.4
RTKM          195      50.8
SBER          364      53.3
TATN          308      51.6
VTBR          147      46.3
```
Причины состояний: {"AFLT": {"below_quorum": 2671, "entry": 22, "exit": 22, "hold": 3011}, "ALRS": {"below_quorum": 2815, "entry": 19, "exit": 19, "hold": 2873}, "HYDR": {"below_quorum": 2815, "entry": 16, "exit": 16, "hold": 2879}, "IRAO": {"below_quorum": 2496, "entry": 21, "exit": 21, "hold": 3078, "unknown_entry": 56}, "LKOH": {"below_quorum": 2111, "entry": 18, "exit": 18, "hold": 3579}, "LSRG": {"below_quorum": 2926, "entry": 17, "exit": 17, "hold": 2728}, "MGNT": {"below_quorum": 2917, "entry": 20, "exit": 20, "hold": 2769}, "MOEX": {"below_quorum": 2222, "entry": 23, "exit": 23, "hold": 3458}, "MTLR": {"below_quorum": 3182, "entry": 15, "exit": 15, "hold": 2514}, "MTSS": {"below_quorum": 2558, "entry": 21, "exit": 21, "hold": 3099}, "NVTK": {"below_quorum": 2236, "entry": 19, "exit": 19, "hold": 3452}, "OGKB": {"below_quorum": 3077, "entry": 18, "exit": 18, "hold": 2610}, "PHOR": {"below_quorum": 2451, "entry": 18, "exit": 17, "hold": 3224}, "RTKM": {"below_quorum": 2825, "entry": 14, "exit": 14, "hold": 2872}, "SBER": {"below_quorum": 1993, "entry": 22, "exit": 22, "hold": 3689}, "TATN": {"below_quorum": 2485, "entry": 25, "exit": 25, "hold": 3191}, "VTBR": {"below_quorum": 2841, "entry": 23, "exit": 23, "hold": 2839}}
Бары, снятые unit-маской фазы: {"votes": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book   year  phase  days  new  lost
votes  2015     48  2261  675   822
votes  2016     42  2907  840   602
votes  2017     36  1977  750   824
votes  2018     43  1933  701   862
votes  2019     50  2665  985   720
votes  2020     45  2465  869   793
votes  2021     44  2338  975   673
```
Три голоса: число own H4 баров; неизвестность отдельно.
```
ticker    ST    H1     D  Dunk
AFLT    2682  2919  3033     0
ALRS    2985  3116  2829     0
HYDR    2842  2817  2895     0
IRAO    2816  2805  3123    90
LKOH    2892  3087  3591     0
LSRG    2913  2825  2745     0
MGNT    2798  2947  2789     0
MOEX    2780  2990  3531     0
MTLR    2449  2586  2469     0
MTSS    3024  3056  3195     0
NVTK    3203  3027  3471     0
OGKB    2829  2842  2628     0
PHOR    3061  3133  3307     0
RTKM    2800  2902  2886     0
SBER    2999  3032  3711     0
TATN    3124  3166  3216     0
VTBR    2447  2747  2862     0
```

raw; scale 5.666666666666667; books 1; live union 3; live per book [3]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.43254  0.46429
```
Commission% 5.0; base correlation 0.762685379676731; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 51.79999999999999
```
ticker  live.days  orig.WR%
AFLT          342      48.5
ALRS          203      54.7
HYDR           17      52.9
IRAO          145      55.2
LKOH          358      53.6
LSRG          171      48.5
MGNT           74        50
MOEX          135      48.1
MTLR           61      57.4
MTSS          191      51.3
NVTK          380      52.9
OGKB          219      54.8
PHOR          296      52.4
RTKM          195      50.8
SBER          364        53
TATN          308      51.3
VTBR          147      46.3
```
Причины состояний: {"AFLT": {"below_quorum": 2671, "entry": 22, "exit": 22, "hold": 3011}, "ALRS": {"below_quorum": 2815, "entry": 19, "exit": 19, "hold": 2873}, "HYDR": {"below_quorum": 2815, "entry": 16, "exit": 16, "hold": 2879}, "IRAO": {"below_quorum": 2496, "entry": 21, "exit": 21, "hold": 3078, "unknown_entry": 56}, "LKOH": {"below_quorum": 2111, "entry": 18, "exit": 18, "hold": 3579}, "LSRG": {"below_quorum": 2926, "entry": 17, "exit": 17, "hold": 2728}, "MGNT": {"below_quorum": 2917, "entry": 20, "exit": 20, "hold": 2769}, "MOEX": {"below_quorum": 2222, "entry": 23, "exit": 23, "hold": 3458}, "MTLR": {"below_quorum": 3182, "entry": 15, "exit": 15, "hold": 2514}, "MTSS": {"below_quorum": 2558, "entry": 21, "exit": 21, "hold": 3099}, "NVTK": {"below_quorum": 2236, "entry": 19, "exit": 19, "hold": 3452}, "OGKB": {"below_quorum": 3077, "entry": 18, "exit": 18, "hold": 2610}, "PHOR": {"below_quorum": 2451, "entry": 18, "exit": 17, "hold": 3224}, "RTKM": {"below_quorum": 2825, "entry": 14, "exit": 14, "hold": 2872}, "SBER": {"below_quorum": 1993, "entry": 22, "exit": 22, "hold": 3689}, "TATN": {"below_quorum": 2485, "entry": 25, "exit": 25, "hold": 3191}, "VTBR": {"below_quorum": 2841, "entry": 23, "exit": 23, "hold": 2839}}
Бары, снятые unit-маской фазы: {"votes": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book   year  phase  days  new  lost
votes  2015     48  2261  675   822
votes  2016     42  2907  840   602
votes  2017     36  1977  750   824
votes  2018     43  1933  701   862
votes  2019     50  2665  985   720
votes  2020     45  2465  869   793
votes  2021     44  2338  975   673
```
Три голоса: число own H4 баров; неизвестность отдельно.
```
ticker    ST    H1     D  Dunk
AFLT    2682  2919  3033     0
ALRS    2985  3116  2829     0
HYDR    2842  2817  2895     0
IRAO    2816  2805  3123    90
LKOH    2892  3087  3591     0
LSRG    2913  2825  2745     0
MGNT    2798  2947  2789     0
MOEX    2780  2990  3531     0
MTLR    2449  2586  2469     0
MTSS    3024  3056  3195     0
NVTK    3203  3027  3471     0
OGKB    2829  2842  2628     0
PHOR    3061  3133  3307     0
RTKM    2800  2902  2886     0
SBER    2999  3032  3711     0
TATN    3124  3166  3216     0
VTBR    2447  2747  2862     0
```

## G47C half core, half pullback

### G47C01

```
metric               dv       raw
Sharpe            0.897     0.613
ret.cal%        10.3265   7.97421
exposure%       30.3647   30.2647
trades/y        6.16026   6.11908
DD%            -10.8347  -11.7118
orig17%         51.6941   51.3118
active%         51.6941   51.3118
half1             0.795     0.739
half2             1.125     0.408
next              0.915     0.632
port.DD%         -10.84    -10.22
orig.measure%   30.2262   46.1202
orig.K%         29.2084   45.0123
next.ret.cal%    10.503   8.15131
```

Допуск: False; Sharpe whole/halves; calendar income; orig17 below control

dv; scale 5.666666666666667; books 2; live union 3; live per book [3, 3]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.44048  0.44048
2        3       84  0.44048  0.44048
```
Commission% 8.770833333333334; base correlation 0.9454924902946071; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 51.694117647058825
```
ticker  live.days  orig.WR%
AFLT          285      52.3
ALRS          159      55.3
HYDR           58      55.2
IRAO          112      49.1
LKOH          261      52.1
LSRG          136      49.3
MGNT           49      40.8
MOEX           97      50.5
MTLR           52      55.8
MTSS          152      51.3
NVTK          329      52.9
OGKB          164      56.1
PHOR          239      51.5
RTKM           95      52.6
SBER          258      51.6
TATN          252      52.8
VTBR          115      49.6
```
Причины состояний: {"AFLT": {"discard_first": 1884, "entry": 12, "hold": 24, "off": 3794, "timeout": 12}, "ALRS": {"discard_first": 1896, "entry": 6, "exit_st": 1, "hold": 12, "off": 3806, "timeout": 5}, "HYDR": {"discard_first": 1898, "entry": 5, "exit_seat": 1, "hold": 10, "off": 3808, "timeout": 4}, "IRAO": {"discard_first": 1878, "entry": 6, "exit_st": 1, "hold": 12, "off": 3770, "timeout": 5}, "LKOH": {"discard_first": 1871, "entry": 19, "exit_st": 4, "hold": 36, "off": 3781, "timeout": 15}, "LSRG": {"discard_first": 1888, "entry": 10, "hold": 19, "off": 3761, "timeout": 10}, "MGNT": {"discard_first": 1900, "entry": 4, "hold": 8, "off": 3810, "timeout": 4}, "MOEX": {"discard_first": 1894, "entry": 7, "exit_st": 1, "hold": 14, "off": 3804, "timeout": 6}, "MTLR": {"discard_first": 1898, "entry": 5, "exit_seat": 1, "hold": 10, "off": 3808, "timeout": 4}, "MTSS": {"discard_first": 1875, "entry": 12, "exit_st": 1, "hold": 23, "off": 3776, "stale": 1, "timeout": 11}, "NVTK": {"discard_first": 1853, "entry": 28, "exit_st": 4, "hold": 53, "off": 3763, "stale": 1, "timeout": 24}, "OGKB": {"discard_first": 1891, "entry": 9, "exit_st": 1, "hold": 16, "off": 3798, "timeout": 8}, "PHOR": {"discard_first": 1875, "entry": 17, "exit_st": 1, "hold": 32, "off": 3769, "timeout": 16}, "RTKM": {"discard_first": 1892, "entry": 8, "hold": 16, "off": 3801, "timeout": 8}, "SBER": {"discard_first": 1872, "entry": 18, "hold": 36, "off": 3782, "timeout": 18}, "TATN": {"discard_first": 1866, "entry": 21, "hold": 42, "off": 3776, "timeout": 21}, "VTBR": {"discard_first": 1884, "entry": 12, "hold": 24, "off": 3794, "timeout": 12}}
Бары, снятые unit-маской фазы: {"core": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}, "satellite": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book       year  phase  days  new  lost
core       2015    147  2408    0     0
core       2016    139  2669    0     0
core       2017    140  2051    0     0
core       2018    141  2094    0     0
core       2019    145  2400    0     0
core       2020    129  2389    0     0
core       2021    142  2036    0     0
satellite  2015     33    33    5  2380
satellite  2016     25    25    1  2645
satellite  2017     35    35    5  2021
satellite  2018     39    39    0  2055
satellite  2019     20    20    0  2380
satellite  2020     23    23    2  2368
satellite  2021     24    24    4  2016
```

raw; scale 5.666666666666667; books 2; live union 3; live per book [3, 3]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.43254  0.46429
2        3       84  0.43254  0.46429
```
Commission% 8.675; base correlation 0.9258701837913578; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 51.311764705882354
```
ticker  live.days  orig.WR%
AFLT          285      51.9
ALRS          159      55.3
HYDR           43      55.8
IRAO          112      49.1
LKOH          261      51.7
LSRG          136      49.3
MGNT           49      40.8
MOEX           89      49.4
MTLR           52      55.8
MTSS          147      49.7
NVTK          329      52.3
OGKB          164      54.9
PHOR          239      51.5
RTKM           95      51.6
SBER          258      51.2
TATN          252      52.4
VTBR          115      49.6
```
Причины состояний: {"AFLT": {"discard_first": 1884, "entry": 12, "hold": 24, "off": 3794, "timeout": 12}, "ALRS": {"discard_first": 1896, "entry": 6, "exit_st": 1, "hold": 12, "off": 3806, "timeout": 5}, "HYDR": {"discard_first": 1902, "entry": 3, "exit_seat": 1, "hold": 6, "off": 3812, "timeout": 2}, "IRAO": {"discard_first": 1878, "entry": 6, "exit_st": 1, "hold": 12, "off": 3770, "timeout": 5}, "LKOH": {"discard_first": 1871, "entry": 19, "exit_st": 4, "hold": 36, "off": 3781, "timeout": 15}, "LSRG": {"discard_first": 1888, "entry": 10, "hold": 19, "off": 3761, "timeout": 10}, "MGNT": {"discard_first": 1900, "entry": 4, "hold": 8, "off": 3810, "timeout": 4}, "MOEX": {"discard_first": 1894, "entry": 7, "exit_st": 1, "hold": 14, "off": 3804, "timeout": 6}, "MTLR": {"discard_first": 1898, "entry": 5, "exit_seat": 1, "hold": 10, "off": 3808, "timeout": 4}, "MTSS": {"discard_first": 1875, "entry": 12, "exit_st": 1, "hold": 23, "off": 3776, "stale": 1, "timeout": 11}, "NVTK": {"discard_first": 1853, "entry": 28, "exit_st": 4, "hold": 53, "off": 3763, "stale": 1, "timeout": 24}, "OGKB": {"discard_first": 1891, "entry": 9, "exit_st": 1, "hold": 16, "off": 3798, "timeout": 8}, "PHOR": {"discard_first": 1875, "entry": 17, "exit_st": 1, "hold": 32, "off": 3769, "timeout": 16}, "RTKM": {"discard_first": 1892, "entry": 8, "hold": 16, "off": 3801, "timeout": 8}, "SBER": {"discard_first": 1872, "entry": 18, "hold": 36, "off": 3782, "timeout": 18}, "TATN": {"discard_first": 1866, "entry": 21, "hold": 42, "off": 3776, "timeout": 21}, "VTBR": {"discard_first": 1884, "entry": 12, "hold": 24, "off": 3794, "timeout": 12}}
Бары, снятые unit-маской фазы: {"core": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}, "satellite": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book       year  phase  days  new  lost
core       2015    147  2408    0     0
core       2016    139  2669    0     0
core       2017    140  2051    0     0
core       2018    141  2094    0     0
core       2019    145  2400    0     0
core       2020    129  2389    0     0
core       2021    142  2036    0     0
satellite  2015     33    33    5  2380
satellite  2016     23    23    1  2647
satellite  2017     35    35    5  2021
satellite  2018     39    39    0  2055
satellite  2019     20    20    0  2380
satellite  2020     23    23    2  2368
satellite  2021     24    24    4  2016
```
### G47C02

```
metric               dv       raw
Sharpe            0.762     0.496
ret.cal%        10.4948   7.90184
exposure%          34.3   34.1471
trades/y        6.12496   6.08377
DD%            -13.9371  -14.6641
orig17%         51.3647   50.9353
active%         51.3647   50.9353
half1             0.555     0.519
half2             1.205     0.471
next              0.772     0.506
port.DD%         -17.84    -17.84
orig.measure%   29.0892   46.6092
orig.K%         31.1882   47.4997
next.ret.cal%   10.6189    8.0254
```

Допуск: False; Sharpe whole/halves; calendar income; orig17 below control

dv; scale 5.666666666666667; books 2; live union 3; live per book [3, 3]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.44048  0.44048
2        3       84  0.44048  0.44048
```
Commission% 8.691666666666666; base correlation 0.9106776283201123; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 51.36470588235296
```
ticker  live.days  orig.WR%
AFLT          286      52.1
ALRS          160      56.9
HYDR           58      55.2
IRAO          114      48.2
LKOH          263      52.1
LSRG          140      48.6
MGNT           49      40.8
MOEX           97      50.5
MTLR           56      51.8
MTSS          153      52.3
NVTK          329      52.9
OGKB          164      56.7
PHOR          242      51.2
RTKM           95      51.6
SBER          258      52.7
TATN          253      53.4
VTBR          117      46.2
```
Причины состояний: {"AFLT": {"discard_first": 1863, "discard_held": 22, "entry": 12, "exit_st": 3, "hold": 66, "off": 3751, "timeout": 9}, "ALRS": {"discard_first": 1887, "discard_held": 9, "entry": 6, "exit_st": 2, "hold": 30, "off": 3788, "timeout": 4}, "HYDR": {"discard_first": 1890, "discard_held": 8, "entry": 5, "exit_seat": 1, "hold": 26, "off": 3792, "timeout": 4}, "IRAO": {"discard_first": 1870, "discard_held": 9, "entry": 6, "exit_st": 3, "hold": 28, "off": 3753, "timeout": 3}, "LKOH": {"discard_first": 1842, "discard_held": 29, "entry": 19, "exit_st": 6, "hold": 94, "off": 3723, "timeout": 13}, "LSRG": {"discard_first": 1871, "discard_held": 18, "entry": 10, "exit_st": 3, "hold": 52, "off": 3726, "stale": 1, "timeout": 7}, "MGNT": {"discard_first": 1893, "discard_held": 7, "entry": 4, "exit_st": 2, "hold": 22, "off": 3796, "timeout": 2}, "MOEX": {"discard_first": 1882, "discard_held": 12, "entry": 7, "exit_st": 1, "hold": 38, "off": 3780, "timeout": 6}, "MTLR": {"discard_first": 1890, "discard_held": 8, "entry": 5, "exit_seat": 1, "exit_st": 1, "hold": 26, "off": 3792, "timeout": 3}, "MTSS": {"discard_first": 1859, "discard_held": 18, "entry": 11, "exit_seat": 2, "exit_st": 2, "hold": 56, "off": 3742, "stale": 2, "timeout": 7}, "NVTK": {"discard_first": 1814, "discard_held": 45, "entry": 27, "exit_st": 7, "hold": 134, "off": 3679, "timeout": 20}, "OGKB": {"discard_first": 1876, "discard_held": 15, "entry": 9, "exit_st": 2, "hold": 45, "off": 3768, "stale": 1, "timeout": 7}, "PHOR": {"discard_first": 1846, "discard_held": 30, "entry": 17, "exit_st": 4, "hold": 89, "off": 3710, "stale": 1, "timeout": 13}, "RTKM": {"discard_first": 1877, "discard_held": 15, "entry": 8, "exit_seat": 1, "hold": 46, "off": 3771, "timeout": 7}, "SBER": {"discard_first": 1848, "discard_held": 29, "entry": 16, "exit_st": 4, "hold": 87, "off": 3729, "stale": 1, "timeout": 12}, "TATN": {"discard_first": 1829, "discard_held": 37, "entry": 21, "exit_seat": 1, "exit_st": 6, "hold": 112, "off": 3702, "stale": 4, "timeout": 14}, "VTBR": {"discard_first": 1866, "discard_held": 20, "entry": 11, "exit_seat": 1, "exit_st": 2, "hold": 62, "off": 3756, "timeout": 8}}
Бары, снятые unit-маской фазы: {"core": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}, "satellite": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book       year  phase  days  new  lost
core       2015    147  2408    0     0
core       2016    139  2669    0     0
core       2017    140  2051    0     0
core       2018    141  2094    0     0
core       2019    145  2400    0     0
core       2020    129  2389    0     0
core       2021    142  2036    0     0
satellite  2015     33    91   15  2332
satellite  2016     25    66    2  2605
satellite  2017     32    88   11  1974
satellite  2018     38   107    0  1987
satellite  2019     19    47    0  2353
satellite  2020     23    64    6  2331
satellite  2021     24    62    7  1981
```

raw; scale 5.666666666666667; books 2; live union 3; live per book [3, 3]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.43254  0.46429
2        3       84  0.43254  0.46429
```
Commission% 8.595833333333333; base correlation 0.8922809821124686; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 50.93529411764706
```
ticker  live.days  orig.WR%
AFLT          286      51.7
ALRS          160      56.2
HYDR           43      55.8
IRAO          114      48.2
LKOH          263      51.7
LSRG          140      48.6
MGNT           49      40.8
MOEX           89      49.4
MTLR           56      51.8
MTSS          148      50.7
NVTK          329      52.3
OGKB          164      55.5
PHOR          242      51.2
RTKM           95      50.5
SBER          258      52.3
TATN          253        53
VTBR          117      46.2
```
Причины состояний: {"AFLT": {"discard_first": 1863, "discard_held": 22, "entry": 12, "exit_st": 3, "hold": 66, "off": 3751, "timeout": 9}, "ALRS": {"discard_first": 1887, "discard_held": 9, "entry": 6, "exit_st": 2, "hold": 30, "off": 3788, "timeout": 4}, "HYDR": {"discard_first": 1898, "discard_held": 4, "entry": 3, "exit_seat": 1, "hold": 14, "off": 3804, "timeout": 2}, "IRAO": {"discard_first": 1870, "discard_held": 9, "entry": 6, "exit_st": 3, "hold": 28, "off": 3753, "timeout": 3}, "LKOH": {"discard_first": 1842, "discard_held": 29, "entry": 19, "exit_st": 6, "hold": 94, "off": 3723, "timeout": 13}, "LSRG": {"discard_first": 1871, "discard_held": 18, "entry": 10, "exit_st": 3, "hold": 52, "off": 3726, "stale": 1, "timeout": 7}, "MGNT": {"discard_first": 1893, "discard_held": 7, "entry": 4, "exit_st": 2, "hold": 22, "off": 3796, "timeout": 2}, "MOEX": {"discard_first": 1882, "discard_held": 12, "entry": 7, "exit_st": 1, "hold": 38, "off": 3780, "timeout": 6}, "MTLR": {"discard_first": 1890, "discard_held": 8, "entry": 5, "exit_seat": 1, "exit_st": 1, "hold": 26, "off": 3792, "timeout": 3}, "MTSS": {"discard_first": 1859, "discard_held": 18, "entry": 11, "exit_seat": 2, "exit_st": 2, "hold": 56, "off": 3742, "stale": 2, "timeout": 7}, "NVTK": {"discard_first": 1814, "discard_held": 45, "entry": 27, "exit_st": 7, "hold": 134, "off": 3679, "timeout": 20}, "OGKB": {"discard_first": 1876, "discard_held": 15, "entry": 9, "exit_st": 2, "hold": 45, "off": 3768, "stale": 1, "timeout": 7}, "PHOR": {"discard_first": 1846, "discard_held": 30, "entry": 17, "exit_st": 4, "hold": 89, "off": 3710, "stale": 1, "timeout": 13}, "RTKM": {"discard_first": 1877, "discard_held": 15, "entry": 8, "exit_seat": 1, "hold": 46, "off": 3771, "timeout": 7}, "SBER": {"discard_first": 1848, "discard_held": 29, "entry": 16, "exit_st": 4, "hold": 87, "off": 3729, "stale": 1, "timeout": 12}, "TATN": {"discard_first": 1829, "discard_held": 37, "entry": 21, "exit_seat": 1, "exit_st": 6, "hold": 112, "off": 3702, "stale": 4, "timeout": 14}, "VTBR": {"discard_first": 1866, "discard_held": 20, "entry": 11, "exit_seat": 1, "exit_st": 2, "hold": 62, "off": 3756, "timeout": 8}}
Бары, снятые unit-маской фазы: {"core": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}, "satellite": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book       year  phase  days  new  lost
core       2015    147  2408    0     0
core       2016    139  2669    0     0
core       2017    140  2051    0     0
core       2018    141  2094    0     0
core       2019    145  2400    0     0
core       2020    129  2389    0     0
core       2021    142  2036    0     0
satellite  2015     33    91   15  2332
satellite  2016     23    60    2  2611
satellite  2017     32    88   11  1974
satellite  2018     38   107    0  1987
satellite  2019     19    47    0  2353
satellite  2020     23    64    6  2331
satellite  2021     24    62    7  1981
```
### G47C03

```
metric               dv       raw
Sharpe            1.001     0.734
ret.cal%        10.6101   8.53846
exposure%       28.6588   28.5824
trades/y        5.66014   5.61896
DD%            -9.43059  -10.2159
orig17%         52.0647   51.6941
active%         52.0647   51.6941
half1             0.949     0.889
half2             1.155     0.471
next              1.014     0.746
port.DD%          -8.51     -8.51
orig.measure%     28.31   42.3077
orig.K%         30.9285   46.0658
next.ret.cal%   10.7313   8.65908
```

Допуск: False; calendar income

dv; scale 5.666666666666667; books 2; live union 3; live per book [3, 2]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.44048  0.44048
2        2       84  0.44048  0.44048
```
Commission% 5.758333333333334; base correlation 0.9587055447773013; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 52.06470588235294
```
ticker  live.days  orig.WR%
AFLT          283        53
ALRS          159        56
HYDR           57      56.1
IRAO          110        50
LKOH          258      51.9
LSRG          134      49.3
MGNT           49      40.8
MOEX           97      49.5
MTLR           50        58
MTSS          151      52.3
NVTK          329      52.9
OGKB          164      56.1
PHOR          235      51.1
RTKM           95      52.6
SBER          258      51.9
TATN          252      53.2
VTBR          113      50.4
```
Причины состояний: {"AFLT": {"discard_first": 1898, "entry": 5, "hold": 10, "off": 3808, "timeout": 5}, "ALRS": {"discard_first": 1904, "entry": 2, "hold": 4, "off": 3814, "timeout": 2}, "HYDR": {"discard_first": 1908, "off": 3818}, "IRAO": {"discard_first": 1884, "entry": 3, "hold": 6, "off": 3776, "timeout": 3}, "LKOH": {"discard_first": 1894, "entry": 7, "exit_st": 2, "hold": 14, "off": 3804, "timeout": 5}, "LSRG": {"discard_first": 1900, "entry": 4, "hold": 7, "off": 3773, "timeout": 4}, "MGNT": {"discard_first": 1906, "entry": 1, "hold": 2, "off": 3816, "timeout": 1}, "MOEX": {"discard_first": 1904, "entry": 2, "hold": 4, "off": 3814, "timeout": 2}, "MTLR": {"discard_first": 1900, "entry": 4, "exit_seat": 1, "hold": 8, "off": 3810, "timeout": 3}, "MTSS": {"discard_first": 1895, "entry": 2, "hold": 4, "off": 3796, "timeout": 2}, "NVTK": {"discard_first": 1886, "entry": 11, "exit_st": 1, "hold": 22, "off": 3796, "timeout": 10}, "OGKB": {"discard_first": 1904, "entry": 2, "hold": 4, "off": 3811, "timeout": 2}, "PHOR": {"discard_first": 1898, "entry": 5, "hold": 10, "off": 3792, "timeout": 5}, "RTKM": {"discard_first": 1904, "entry": 2, "hold": 4, "off": 3813, "timeout": 2}, "SBER": {"discard_first": 1902, "entry": 3, "hold": 6, "off": 3812, "timeout": 3}, "TATN": {"discard_first": 1896, "entry": 6, "hold": 12, "off": 3806, "timeout": 6}, "VTBR": {"discard_first": 1902, "entry": 3, "hold": 6, "off": 3812, "timeout": 3}}
Бары, снятые unit-маской фазы: {"core": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}, "satellite": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book       year  phase  days  new  lost
core       2015    147  2408    0     0
core       2016    139  2669    0     0
core       2017    140  2051    0     0
core       2018    141  2094    0     0
core       2019    145  2400    0     0
core       2020    129  2389    0     0
core       2021    142  2036    0     0
satellite  2015     11    11    1  2398
satellite  2016      9     9    0  2660
satellite  2017     11    11    3  2043
satellite  2018     19    19    0  2075
satellite  2019      1     1    0  2399
satellite  2020      4     4    1  2386
satellite  2021      7     7    1  2030
```

raw; scale 5.666666666666667; books 2; live union 3; live per book [3, 2]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.43254  0.46429
2        2       84  0.43254  0.46429
```
Commission% 5.7041666666666675; base correlation 0.9422959404772809; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 51.69411764705882
```
ticker  live.days  orig.WR%
AFLT          283      52.3
ALRS          159        56
HYDR           42      57.1
IRAO          110        50
LKOH          258      51.6
LSRG          134      49.3
MGNT           49      40.8
MOEX           89      48.3
MTLR           50        58
MTSS          146      50.7
NVTK          329      52.3
OGKB          164      54.9
PHOR          235      51.1
RTKM           95      51.6
SBER          258      51.6
TATN          252      52.8
VTBR          113      50.4
```
Причины состояний: {"AFLT": {"discard_first": 1898, "entry": 5, "hold": 10, "off": 3808, "timeout": 5}, "ALRS": {"discard_first": 1904, "entry": 2, "hold": 4, "off": 3814, "timeout": 2}, "HYDR": {"discard_first": 1908, "off": 3818}, "IRAO": {"discard_first": 1884, "entry": 3, "hold": 6, "off": 3776, "timeout": 3}, "LKOH": {"discard_first": 1894, "entry": 7, "exit_st": 2, "hold": 14, "off": 3804, "timeout": 5}, "LSRG": {"discard_first": 1900, "entry": 4, "hold": 7, "off": 3773, "timeout": 4}, "MGNT": {"discard_first": 1906, "entry": 1, "hold": 2, "off": 3816, "timeout": 1}, "MOEX": {"discard_first": 1904, "entry": 2, "hold": 4, "off": 3814, "timeout": 2}, "MTLR": {"discard_first": 1900, "entry": 4, "exit_seat": 1, "hold": 8, "off": 3810, "timeout": 3}, "MTSS": {"discard_first": 1895, "entry": 2, "hold": 4, "off": 3796, "timeout": 2}, "NVTK": {"discard_first": 1886, "entry": 11, "exit_st": 1, "hold": 22, "off": 3796, "timeout": 10}, "OGKB": {"discard_first": 1904, "entry": 2, "hold": 4, "off": 3811, "timeout": 2}, "PHOR": {"discard_first": 1898, "entry": 5, "hold": 10, "off": 3792, "timeout": 5}, "RTKM": {"discard_first": 1904, "entry": 2, "hold": 4, "off": 3813, "timeout": 2}, "SBER": {"discard_first": 1902, "entry": 3, "hold": 6, "off": 3812, "timeout": 3}, "TATN": {"discard_first": 1896, "entry": 6, "hold": 12, "off": 3806, "timeout": 6}, "VTBR": {"discard_first": 1902, "entry": 3, "hold": 6, "off": 3812, "timeout": 3}}
Бары, снятые unit-маской фазы: {"core": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}, "satellite": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book       year  phase  days  new  lost
core       2015    147  2408    0     0
core       2016    139  2669    0     0
core       2017    140  2051    0     0
core       2018    141  2094    0     0
core       2019    145  2400    0     0
core       2020    129  2389    0     0
core       2021    142  2036    0     0
satellite  2015     11    11    1  2398
satellite  2016      9     9    0  2660
satellite  2017     11    11    3  2043
satellite  2018     19    19    0  2075
satellite  2019      1     1    0  2399
satellite  2020      4     4    1  2386
satellite  2021      7     7    1  2030
```
### G47C04

```
metric              dv       raw
Sharpe           0.835     0.561
ret.cal%       9.73109   7.43409
exposure%      29.8882   29.8176
trades/y       5.66014   5.61896
DD%             -10.81  -11.5141
orig17%        51.9824   51.5588
active%        51.9824   51.5588
half1            0.722     0.671
half2            1.128     0.373
next             0.841     0.567
port.DD%        -11.33    -11.33
orig.measure%  34.2494   49.7697
orig.K%        30.5495   46.2288
next.ret.cal%  9.80758   7.50763
```

Допуск: False; Sharpe whole/halves; calendar income

dv; scale 5.666666666666667; books 2; live union 3; live per book [3, 2]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.44048  0.44048
2        2       84  0.44048  0.44048
```
Commission% 5.758333333333334; base correlation 0.9366787434534327; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 51.98235294117647
```
ticker  live.days  orig.WR%
AFLT          283        53
ALRS          160      56.9
HYDR           57      56.1
IRAO          110        50
LKOH          258      52.3
LSRG          136      49.3
MGNT           49      40.8
MOEX           97      49.5
MTLR           52      55.8
MTSS          153      52.3
NVTK          329      52.6
OGKB          164      56.7
PHOR          235      51.5
RTKM           95      51.6
SBER          258      51.9
TATN          253        53
VTBR          113      50.4
```
Причины состояний: {"AFLT": {"discard_first": 1890, "discard_held": 9, "entry": 5, "exit_st": 1, "hold": 26, "off": 3791, "timeout": 4}, "ALRS": {"discard_first": 1901, "discard_held": 3, "entry": 2, "exit_st": 1, "hold": 10, "off": 3808, "timeout": 1}, "HYDR": {"discard_first": 1908, "off": 3818}, "IRAO": {"discard_first": 1880, "discard_held": 5, "entry": 3, "exit_st": 2, "hold": 14, "off": 3767, "timeout": 1}, "LKOH": {"discard_first": 1885, "discard_held": 9, "entry": 7, "exit_st": 3, "hold": 32, "off": 3786, "timeout": 4}, "LSRG": {"discard_first": 1893, "discard_held": 7, "entry": 4, "exit_st": 2, "hold": 20, "off": 3759, "stale": 1, "timeout": 2}, "MGNT": {"discard_first": 1905, "discard_held": 1, "entry": 1, "exit_st": 1, "hold": 4, "off": 3814}, "MOEX": {"discard_first": 1900, "discard_held": 4, "entry": 2, "hold": 12, "off": 3806, "timeout": 2}, "MTLR": {"discard_first": 1894, "discard_held": 6, "entry": 4, "exit_seat": 1, "exit_st": 1, "hold": 20, "off": 3798, "timeout": 2}, "MTSS": {"discard_first": 1891, "discard_held": 4, "entry": 2, "hold": 12, "off": 3788, "timeout": 2}, "NVTK": {"discard_first": 1868, "discard_held": 19, "entry": 11, "exit_st": 2, "hold": 58, "off": 3759, "timeout": 9}, "OGKB": {"discard_first": 1900, "discard_held": 4, "entry": 2, "hold": 12, "off": 3803, "timeout": 2}, "PHOR": {"discard_first": 1889, "discard_held": 9, "entry": 5, "exit_st": 1, "hold": 28, "off": 3774, "timeout": 4}, "RTKM": {"discard_first": 1900, "discard_held": 4, "entry": 2, "hold": 12, "off": 3805, "timeout": 2}, "SBER": {"discard_first": 1899, "discard_held": 4, "entry": 3, "exit_st": 3, "hold": 12, "off": 3805}, "TATN": {"discard_first": 1886, "discard_held": 10, "entry": 6, "exit_st": 4, "hold": 29, "off": 3786, "stale": 3, "timeout": 2}, "VTBR": {"discard_first": 1897, "discard_held": 5, "entry": 3, "exit_st": 1, "hold": 16, "off": 3802, "timeout": 2}}
Бары, снятые unit-маской фазы: {"core": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}, "satellite": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book       year  phase  days  new  lost
core       2015    147  2408    0     0
core       2016    139  2669    0     0
core       2017    140  2051    0     0
core       2018    141  2094    0     0
core       2019    145  2400    0     0
core       2020    129  2389    0     0
core       2021    142  2036    0     0
satellite  2015     11    28    3  2383
satellite  2016      9    24    0  2645
satellite  2017     11    29    8  2030
satellite  2018     19    52    0  2042
satellite  2019      1     3    0  2397
satellite  2020      4    12    3  2380
satellite  2021      7    17    2  2021
```

raw; scale 5.666666666666667; books 2; live union 3; live per book [3, 2]
continuous source origin; completed own D; calendar event first global H4; one aggregate native state before one cm/lag/fee
```
cap      stock%  sum%
desired      50   100
held p       50   100
held pp      50   100
```
```
book  live  reviews     turn    empty
1        3       84  0.43254  0.46429
2        2       84  0.43254  0.46429
```
Commission% 5.7041666666666675; base correlation 0.9212547328964774; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 51.55882352941177
```
ticker  live.days  orig.WR%
AFLT          283      52.3
ALRS          160      56.2
HYDR           42      57.1
IRAO          110        50
LKOH          258      51.9
LSRG          136      49.3
MGNT           49      40.8
MOEX           89      48.3
MTLR           52      55.8
MTSS          148      50.7
NVTK          329        52
OGKB          164      55.5
PHOR          235      51.5
RTKM           95      50.5
SBER          258      51.6
TATN          253      52.6
VTBR          113      50.4
```
Причины состояний: {"AFLT": {"discard_first": 1890, "discard_held": 9, "entry": 5, "exit_st": 1, "hold": 26, "off": 3791, "timeout": 4}, "ALRS": {"discard_first": 1901, "discard_held": 3, "entry": 2, "exit_st": 1, "hold": 10, "off": 3808, "timeout": 1}, "HYDR": {"discard_first": 1908, "off": 3818}, "IRAO": {"discard_first": 1880, "discard_held": 5, "entry": 3, "exit_st": 2, "hold": 14, "off": 3767, "timeout": 1}, "LKOH": {"discard_first": 1885, "discard_held": 9, "entry": 7, "exit_st": 3, "hold": 32, "off": 3786, "timeout": 4}, "LSRG": {"discard_first": 1893, "discard_held": 7, "entry": 4, "exit_st": 2, "hold": 20, "off": 3759, "stale": 1, "timeout": 2}, "MGNT": {"discard_first": 1905, "discard_held": 1, "entry": 1, "exit_st": 1, "hold": 4, "off": 3814}, "MOEX": {"discard_first": 1900, "discard_held": 4, "entry": 2, "hold": 12, "off": 3806, "timeout": 2}, "MTLR": {"discard_first": 1894, "discard_held": 6, "entry": 4, "exit_seat": 1, "exit_st": 1, "hold": 20, "off": 3798, "timeout": 2}, "MTSS": {"discard_first": 1891, "discard_held": 4, "entry": 2, "hold": 12, "off": 3788, "timeout": 2}, "NVTK": {"discard_first": 1868, "discard_held": 19, "entry": 11, "exit_st": 2, "hold": 58, "off": 3759, "timeout": 9}, "OGKB": {"discard_first": 1900, "discard_held": 4, "entry": 2, "hold": 12, "off": 3803, "timeout": 2}, "PHOR": {"discard_first": 1889, "discard_held": 9, "entry": 5, "exit_st": 1, "hold": 28, "off": 3774, "timeout": 4}, "RTKM": {"discard_first": 1900, "discard_held": 4, "entry": 2, "hold": 12, "off": 3805, "timeout": 2}, "SBER": {"discard_first": 1899, "discard_held": 4, "entry": 3, "exit_st": 3, "hold": 12, "off": 3805}, "TATN": {"discard_first": 1886, "discard_held": 10, "entry": 6, "exit_st": 4, "hold": 29, "off": 3786, "stale": 3, "timeout": 2}, "VTBR": {"discard_first": 1897, "discard_held": 5, "entry": 3, "exit_st": 1, "hold": 16, "off": 3802, "timeout": 2}}
Бары, снятые unit-маской фазы: {"core": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}, "satellite": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug47.json.
books are structural desired diagnostics; no separate book P&L sum; unit-caused rejection is not calendar alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book       year  phase  days  new  lost
core       2015    147  2408    0     0
core       2016    139  2669    0     0
core       2017    140  2051    0     0
core       2018    141  2094    0     0
core       2019    145  2400    0     0
core       2020    129  2389    0     0
core       2021    142  2036    0     0
satellite  2015     11    28    3  2383
satellite  2016      9    24    0  2645
satellite  2017     11    29    8  2030
satellite  2018     19    52    0  2042
satellite  2019      1     3    0  2397
satellite  2020      4    12    3  2380
satellite  2021      7    17    2  2021
```

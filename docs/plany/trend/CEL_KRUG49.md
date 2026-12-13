# CEL_KRUG49: разработка по 30.12.2021

Основные определения: исходные 17 бумаг, inactive0 и календарная доходность. Прежние столбцы по активным дням остаются диагностикой.
Одна семья: fixed native A128 и исходная H1 phase S3h, спроецированная на actual ownH4 source-event. Teacher m=1, общий C02 top3; cash или rotate.
К воротам допускается только dv. Raw/exd справочные. Shadow C02 WPA504/p50/min20 и оцениваемая S3h сохранены.
Native книги соединяются устойчивым affine до единственного cm, лага и комиссии. Одна месячная top3, union≤3. Номинальный scale17/3 фиксирован; желаемые и реально удержанные веса проверяются отдельно.
Две внешние книги A/T; anchor сохраняет внутренние1/3+2/3. На unit-valid примерах одинаковые native книги воспроизводят первую книгу точно. Неопределённые денежные переходы прежнего C02 не копируются: обязательные отказы 44.1 показаны отдельно, без заявления о alpha новой стратегии.
Состояния непрерывны от начала источника; H1 membership проверяется по прежнему aggregation; same legacy ownH4 event, без новой UTC certification. На годе, половине или воротах нет перезапуска. UNKNOWN нужных денег или выхода блокирует всю точку, не заменяется нулевой прибылью.
Прежний floor S4x: 51.882352941176464; source SHA ea5732f413e2d250a633bec800afdc964a9b0adc44d28f186cc1337fd467eeb0
C02 только для сравнения: 52.57058823529411; SHA 337390cea7d0f4cbb70ce5d8b7cd741630cf2958ba3aa905087ef7dfb19c7821
Названо до проверки перекрытия с историей: {'G49A': 'S4-H4-p40-m3-L-f0+t3a2of3r0+mx60q50a2of3r1+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv'}
Без кандидата: {}
Допуск по истории использует первые 129 открытий и отдельную численную проверку; резерв или none допустимы.


Объявлено 8; попыток 8; сохранено реальных 8; blocked 0.
UNKNOWN семейства не допускаются; K отсутствующего соседа не заменяется нулём.
{"G49A": {"blocked_names": [], "completed_names": ["S4-H4-p40-m3-L-f0+t3a1of3r0+mx60q50a2of3r1+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv", "S4-H4-p40-m3-L-f0+t3a1of3r1+mx60q50a2of3r1+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv", "S4-H4-p40-m3-L-f0+t3a2of3r0+mx60q50a2of3r1+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv", "S4-H4-p40-m3-L-f0+t3a2of3r1+mx60q50a2of3r1+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv", "S4-H4-p40-m3-L-f0+t3a1of3r0+mx60q50a2of3r1+mf100e50+hDN50+ch126a63wpa504p50top3wS50", "S4-H4-p40-m3-L-f0+t3a1of3r1+mx60q50a2of3r1+mf100e50+hDN50+ch126a63wpa504p50top3wS50", "S4-H4-p40-m3-L-f0+t3a2of3r0+mx60q50a2of3r1+mf100e50+hDN50+ch126a63wpa504p50top3wS50", "S4-H4-p40-m3-L-f0+t3a2of3r1+mx60q50a2of3r1+mf100e50+hDN50+ch126a63wpa504p50top3wS50"], "status": "complete"}}
- G49A01: `S4-H4-p40-m3-L-f0+t3a1of3r0+mx60q50a2of3r1+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv`
- G49A02: `S4-H4-p40-m3-L-f0+t3a1of3r1+mx60q50a2of3r1+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv`
- G49A03: `S4-H4-p40-m3-L-f0+t3a2of3r0+mx60q50a2of3r1+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv`
- G49A04: `S4-H4-p40-m3-L-f0+t3a2of3r1+mx60q50a2of3r1+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv`

## G49A fixed A128 and projected original H1 teacher

### G49A01

```
metric               dv      raw
Sharpe            1.088    0.811
ret.cal%        19.5093  15.7707
exposure%       50.2588  50.0294
trades/y         8.4961  8.39608
DD%            -15.8382   -17.62
orig17%         52.3059       52
active%         52.3059       52
half1             0.991    0.943
half2             1.324    0.596
next              1.114    0.835
port.DD%         -14.92   -13.33
orig.measure%         0  11.8478
orig.K%               0  11.9928
next.ret.cal%   19.9258  16.1544
```

Допуск: True; 

dv; scale 5.666666666666667; books 2; live union 3; live per book [3, 3]
continuous source origin; original H1 phase/unit before exact actual membership; same legacy ownH4 source-event; frozen on foreign keys; shared C02 top3; one aggregate before cm/lag/fee; physical UTC completion not certified
Внутренние книги anchor: {"book_count": 2, "book_weights": [0.33333333333333337, 0.6666666666666666], "maxn": 3, "maxn_by_book": [3, 3]}
```
cap       stock%  sum%
desired  44.4444   100
held p   44.4444   100
held pp  44.4444   100
```
```
book  live  reviews     turn    empty
1        3       84  0.44048  0.44048
2        3       84  0.44048  0.44048
```
Commission% 7.73888888888889; base correlation 0.9494570723423694; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 52.30588235294118
```
ticker  live.days  orig.WR%
AFLT          290      52.4
ALRS          168      54.8
HYDR           57      54.4
IRAO          118      52.5
LKOH          269      53.2
LSRG          139      49.6
MGNT           51      43.1
MOEX          107      49.5
MTLR           48      62.5
MTSS          178      53.4
NVTK          336        53
OGKB          174      55.7
PHOR          252      50.4
RTKM          120      49.2
SBER          266      51.5
TATN          256      53.1
VTBR          116      50.9
```
Причины состояний: {"AFLT": {"flat": 2699, "safe": 3027}, "ALRS": {"flat": 2496, "safe": 3230}, "HYDR": {"flat": 2804, "safe": 2922}, "IRAO": {"flat": 2753, "safe": 2919}, "LKOH": {"flat": 2505, "safe": 3221}, "LSRG": {"flat": 2763, "safe": 2925}, "MGNT": {"flat": 2663, "safe": 3063}, "MOEX": {"flat": 2615, "safe": 3111}, "MTLR": {"flat": 3035, "safe": 2691}, "MTSS": {"flat": 2536, "safe": 3163}, "NVTK": {"flat": 2584, "safe": 3142}, "OGKB": {"flat": 2789, "safe": 2934}, "PHOR": {"flat": 2482, "safe": 3228}, "RTKM": {"flat": 2723, "safe": 3002}, "SBER": {"flat": 2570, "safe": 3156}, "TATN": {"flat": 2433, "safe": 3293}, "VTBR": {"flat": 2874, "safe": 2852}}
Бары, снятые unit-маской фазы: {"anchor": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}, "teacher": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug49.json.
outer A/T structural desired diagnostics; anchor retains two internal books; no book P&L sum or standalone anchor monetary verdict; unit rejection is not alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book     year  phase  days  new  lost
anchor   2015    147  2408    0     0
anchor   2016    139  2669    0     0
anchor   2017    140  2051    0     0
anchor   2018    141  2094    0     0
anchor   2019    145  2400    0     0
anchor   2020    129  2389    0     0
anchor   2021    142  2036    0     0
teacher  2015    187  2509  244   143
teacher  2016    173  2737  225   157
teacher  2017    177  2146  260   165
teacher  2018    176  2196  235   133
teacher  2019    176  2520  256   136
teacher  2020    174  2533  308   164
teacher  2021    167  2186  247    97
```
События и flags: {"AFLT": {"teacher_safe": 3027}, "ALRS": {"teacher_safe": 3230}, "HYDR": {"teacher_safe": 2922}, "IRAO": {"teacher_safe": 2919}, "LKOH": {"teacher_safe": 3221}, "LSRG": {"teacher_safe": 2925}, "MGNT": {"teacher_safe": 3063}, "MOEX": {"teacher_safe": 3111}, "MTLR": {"teacher_safe": 2691}, "MTSS": {"teacher_safe": 3163}, "NVTK": {"teacher_safe": 3142}, "OGKB": {"teacher_safe": 2934}, "PHOR": {"teacher_safe": 3228}, "RTKM": {"teacher_safe": 3002}, "SBER": {"teacher_safe": 3156}, "TATN": {"teacher_safe": 3293}, "VTBR": {"teacher_safe": 2852}}

raw; scale 5.666666666666667; books 2; live union 3; live per book [3, 3]
continuous source origin; original H1 phase/unit before exact actual membership; same legacy ownH4 source-event; frozen on foreign keys; shared C02 top3; one aggregate before cm/lag/fee; physical UTC completion not certified
Внутренние книги anchor: {"book_count": 2, "book_weights": [0.33333333333333337, 0.6666666666666666], "maxn": 3, "maxn_by_book": [3, 3]}
```
cap       stock%  sum%
desired  44.4444   100
held p   44.4444   100
held pp  44.4444   100
```
```
book  live  reviews     turn    empty
1        3       84  0.43254  0.46429
2        3       84  0.43254  0.46429
```
Commission% 7.633333333333334; base correlation 0.9326891406071127; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 52.0
```
ticker  live.days  orig.WR%
AFLT          290      51.7
ALRS          168      54.8
HYDR           42      54.8
IRAO          118      52.5
LKOH          269      52.8
LSRG          139      49.6
MGNT           51      43.1
MOEX           99      48.5
MTLR           48      62.5
MTSS          167      53.3
NVTK          336      52.4
OGKB          174      54.6
PHOR          252      50.4
RTKM          120      48.3
SBER          266      51.1
TATN          256      52.7
VTBR          116      50.9
```
Причины состояний: {"AFLT": {"flat": 2699, "safe": 3027}, "ALRS": {"flat": 2496, "safe": 3230}, "HYDR": {"flat": 2804, "safe": 2922}, "IRAO": {"flat": 2753, "safe": 2919}, "LKOH": {"flat": 2505, "safe": 3221}, "LSRG": {"flat": 2763, "safe": 2925}, "MGNT": {"flat": 2663, "safe": 3063}, "MOEX": {"flat": 2615, "safe": 3111}, "MTLR": {"flat": 3035, "safe": 2691}, "MTSS": {"flat": 2536, "safe": 3163}, "NVTK": {"flat": 2584, "safe": 3142}, "OGKB": {"flat": 2789, "safe": 2934}, "PHOR": {"flat": 2482, "safe": 3228}, "RTKM": {"flat": 2723, "safe": 3002}, "SBER": {"flat": 2570, "safe": 3156}, "TATN": {"flat": 2433, "safe": 3293}, "VTBR": {"flat": 2874, "safe": 2852}}
Бары, снятые unit-маской фазы: {"anchor": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}, "teacher": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug49.json.
outer A/T structural desired diagnostics; anchor retains two internal books; no book P&L sum or standalone anchor monetary verdict; unit rejection is not alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book     year  phase  days  new  lost
anchor   2015    147  2408    0     0
anchor   2016    139  2669    0     0
anchor   2017    140  2051    0     0
anchor   2018    141  2094    0     0
anchor   2019    145  2400    0     0
anchor   2020    129  2389    0     0
anchor   2021    142  2036    0     0
teacher  2015    187  2509  244   143
teacher  2016    173  2737  225   157
teacher  2017    177  2146  260   165
teacher  2018    176  2196  235   133
teacher  2019    176  2520  256   136
teacher  2020    174  2533  308   164
teacher  2021    167  2186  247    97
```
События и flags: {"AFLT": {"teacher_safe": 3027}, "ALRS": {"teacher_safe": 3230}, "HYDR": {"teacher_safe": 2922}, "IRAO": {"teacher_safe": 2919}, "LKOH": {"teacher_safe": 3221}, "LSRG": {"teacher_safe": 2925}, "MGNT": {"teacher_safe": 3063}, "MOEX": {"teacher_safe": 3111}, "MTLR": {"teacher_safe": 2691}, "MTSS": {"teacher_safe": 3163}, "NVTK": {"teacher_safe": 3142}, "OGKB": {"teacher_safe": 2934}, "PHOR": {"teacher_safe": 3228}, "RTKM": {"teacher_safe": 3002}, "SBER": {"teacher_safe": 3156}, "TATN": {"teacher_safe": 3293}, "VTBR": {"teacher_safe": 2852}}
### G49A02

```
metric               dv       raw
Sharpe            1.081     0.806
ret.cal%         21.628   17.5553
exposure%       55.8647   55.6765
trades/y        9.66108   9.56105
DD%            -17.7765  -19.8271
orig17%         52.4353   52.1353
active%         52.4353   52.1353
half1             1.007     0.955
half2             1.275     0.559
next              1.106     0.831
port.DD%         -15.75    -14.36
orig.measure%         0   12.3913
orig.K%               0      12.5
next.ret.cal%    22.084   18.0071
```

Допуск: True; 

dv; scale 5.666666666666667; books 2; live union 3; live per book [3, 3]
continuous source origin; original H1 phase/unit before exact actual membership; same legacy ownH4 source-event; frozen on foreign keys; shared C02 top3; one aggregate before cm/lag/fee; physical UTC completion not certified
Внутренние книги anchor: {"book_count": 2, "book_weights": [0.33333333333333337, 0.6666666666666666], "maxn": 3, "maxn_by_book": [3, 3]}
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
Commission% 9.144444444444446; base correlation 0.9505217808272931; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 52.43529411764706
```
ticker  live.days  orig.WR%
AFLT          290      52.4
ALRS          168      54.8
HYDR           57      54.4
IRAO          118      53.4
LKOH          269      53.2
LSRG          139      49.6
MGNT           51      43.1
MOEX          107      49.5
MTLR           48      62.5
MTSS          178      53.9
NVTK          336        53
OGKB          174      55.7
PHOR          252      50.8
RTKM          120      49.2
SBER          266      51.5
TATN          256      53.5
VTBR          116      50.9
```
Причины состояний: {"AFLT": {"flat": 2699, "safe": 3027}, "ALRS": {"flat": 2496, "safe": 3230}, "HYDR": {"flat": 2804, "safe": 2922}, "IRAO": {"flat": 2753, "safe": 2919}, "LKOH": {"flat": 2505, "safe": 3221}, "LSRG": {"flat": 2763, "safe": 2925}, "MGNT": {"flat": 2663, "safe": 3063}, "MOEX": {"flat": 2615, "safe": 3111}, "MTLR": {"flat": 3035, "safe": 2691}, "MTSS": {"flat": 2536, "safe": 3163}, "NVTK": {"flat": 2584, "safe": 3142}, "OGKB": {"flat": 2789, "safe": 2934}, "PHOR": {"flat": 2482, "safe": 3228}, "RTKM": {"flat": 2723, "safe": 3002}, "SBER": {"flat": 2570, "safe": 3156}, "TATN": {"flat": 2433, "safe": 3293}, "VTBR": {"flat": 2874, "safe": 2852}}
Бары, снятые unit-маской фазы: {"anchor": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}, "teacher": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug49.json.
outer A/T structural desired diagnostics; anchor retains two internal books; no book P&L sum or standalone anchor monetary verdict; unit rejection is not alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book     year  phase  days  new  lost
anchor   2015    147  2408    0     0
anchor   2016    139  2669    0     0
anchor   2017    140  2051    0     0
anchor   2018    141  2094    0     0
anchor   2019    145  2400    0     0
anchor   2020    129  2389    0     0
anchor   2021    142  2036    0     0
teacher  2015    187  2509  244   143
teacher  2016    173  2737  225   157
teacher  2017    177  2146  260   165
teacher  2018    176  2196  235   133
teacher  2019    176  2520  256   136
teacher  2020    174  2533  308   164
teacher  2021    167  2186  247    97
```
События и flags: {"AFLT": {"teacher_safe": 3027}, "ALRS": {"teacher_safe": 3230}, "HYDR": {"teacher_safe": 2922}, "IRAO": {"teacher_safe": 2919}, "LKOH": {"teacher_safe": 3221}, "LSRG": {"teacher_safe": 2925}, "MGNT": {"teacher_safe": 3063}, "MOEX": {"teacher_safe": 3111}, "MTLR": {"teacher_safe": 2691}, "MTSS": {"teacher_safe": 3163}, "NVTK": {"teacher_safe": 3142}, "OGKB": {"teacher_safe": 2934}, "PHOR": {"teacher_safe": 3228}, "RTKM": {"teacher_safe": 3002}, "SBER": {"teacher_safe": 3156}, "TATN": {"teacher_safe": 3293}, "VTBR": {"teacher_safe": 2852}}

raw; scale 5.666666666666667; books 2; live union 3; live per book [3, 3]
continuous source origin; original H1 phase/unit before exact actual membership; same legacy ownH4 source-event; frozen on foreign keys; shared C02 top3; one aggregate before cm/lag/fee; physical UTC completion not certified
Внутренние книги anchor: {"book_count": 2, "book_weights": [0.33333333333333337, 0.6666666666666666], "maxn": 3, "maxn_by_book": [3, 3]}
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
Commission% 9.011111111111111; base correlation 0.9340938940117569; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 52.13529411764706
```
ticker  live.days  orig.WR%
AFLT          290      51.7
ALRS          168      54.8
HYDR           42      54.8
IRAO          118      53.4
LKOH          269      52.8
LSRG          139      49.6
MGNT           51      43.1
MOEX           99      48.5
MTLR           48      62.5
MTSS          167      53.9
NVTK          336      52.4
OGKB          174      54.6
PHOR          252      50.8
RTKM          120      48.3
SBER          266      51.1
TATN          256      53.1
VTBR          116      50.9
```
Причины состояний: {"AFLT": {"flat": 2699, "safe": 3027}, "ALRS": {"flat": 2496, "safe": 3230}, "HYDR": {"flat": 2804, "safe": 2922}, "IRAO": {"flat": 2753, "safe": 2919}, "LKOH": {"flat": 2505, "safe": 3221}, "LSRG": {"flat": 2763, "safe": 2925}, "MGNT": {"flat": 2663, "safe": 3063}, "MOEX": {"flat": 2615, "safe": 3111}, "MTLR": {"flat": 3035, "safe": 2691}, "MTSS": {"flat": 2536, "safe": 3163}, "NVTK": {"flat": 2584, "safe": 3142}, "OGKB": {"flat": 2789, "safe": 2934}, "PHOR": {"flat": 2482, "safe": 3228}, "RTKM": {"flat": 2723, "safe": 3002}, "SBER": {"flat": 2570, "safe": 3156}, "TATN": {"flat": 2433, "safe": 3293}, "VTBR": {"flat": 2874, "safe": 2852}}
Бары, снятые unit-маской фазы: {"anchor": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}, "teacher": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug49.json.
outer A/T structural desired diagnostics; anchor retains two internal books; no book P&L sum or standalone anchor monetary verdict; unit rejection is not alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book     year  phase  days  new  lost
anchor   2015    147  2408    0     0
anchor   2016    139  2669    0     0
anchor   2017    140  2051    0     0
anchor   2018    141  2094    0     0
anchor   2019    145  2400    0     0
anchor   2020    129  2389    0     0
anchor   2021    142  2036    0     0
teacher  2015    187  2509  244   143
teacher  2016    173  2737  225   157
teacher  2017    177  2146  260   165
teacher  2018    176  2196  235   133
teacher  2019    176  2520  256   136
teacher  2020    174  2533  308   164
teacher  2021    167  2186  247    97
```
События и flags: {"AFLT": {"teacher_safe": 3027}, "ALRS": {"teacher_safe": 3230}, "HYDR": {"teacher_safe": 2922}, "IRAO": {"teacher_safe": 2919}, "LKOH": {"teacher_safe": 3221}, "LSRG": {"teacher_safe": 2925}, "MGNT": {"teacher_safe": 3063}, "MOEX": {"teacher_safe": 3111}, "MTLR": {"teacher_safe": 2691}, "MTSS": {"teacher_safe": 3163}, "NVTK": {"teacher_safe": 3142}, "OGKB": {"teacher_safe": 2934}, "PHOR": {"teacher_safe": 3228}, "RTKM": {"teacher_safe": 3002}, "SBER": {"teacher_safe": 3156}, "TATN": {"teacher_safe": 3293}, "VTBR": {"teacher_safe": 2852}}
### G49A03

```
metric               dv       raw
Sharpe            1.106     0.812
ret.cal%        19.5328   15.5519
exposure%       50.3471   49.9529
trades/y        9.39631   9.24922
DD%            -16.1676  -17.7065
orig17%         52.4294   52.2176
active%         52.4294   52.2176
half1             0.964     0.895
half2             1.428      0.69
next               1.15     0.853
port.DD%         -15.45    -13.64
orig.measure%         0   11.7391
orig.K%               0   12.2826
next.ret.cal%   20.2212   16.1761
```

Допуск: True; 

dv; scale 5.666666666666667; books 2; live union 3; live per book [3, 3]
continuous source origin; original H1 phase/unit before exact actual membership; same legacy ownH4 source-event; frozen on foreign keys; shared C02 top3; one aggregate before cm/lag/fee; physical UTC completion not certified
Внутренние книги anchor: {"book_count": 2, "book_weights": [0.33333333333333337, 0.6666666666666666], "maxn": 3, "maxn_by_book": [3, 3]}
```
cap       stock%  sum%
desired  38.8889   100
held p   38.8889   100
held pp  38.8889   100
```
```
book  live  reviews     turn    empty
1        3       84  0.44048  0.44048
2        3       84  0.44048  0.44048
```
Commission% 7.8194444444444455; base correlation 0.9349956606629766; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 52.42941176470588
```
ticker  live.days  orig.WR%
AFLT          290      52.4
ALRS          168      54.8
HYDR           57      54.4
IRAO          118      53.4
LKOH          269      53.5
LSRG          139      50.4
MGNT           51      45.1
MOEX          107      49.5
MTLR           48      62.5
MTSS          178      52.8
NVTK          336      52.7
OGKB          174      55.7
PHOR          252      50.4
RTKM          120      48.3
SBER          266      51.5
TATN          256      53.9
VTBR          116        50
```
Причины состояний: {"AFLT": {"flat": 2699, "safe": 3027}, "ALRS": {"flat": 2496, "safe": 3230}, "HYDR": {"flat": 2804, "safe": 2922}, "IRAO": {"flat": 2753, "safe": 2919}, "LKOH": {"flat": 2505, "safe": 3221}, "LSRG": {"flat": 2763, "safe": 2925}, "MGNT": {"flat": 2663, "safe": 3063}, "MOEX": {"flat": 2615, "safe": 3111}, "MTLR": {"flat": 3035, "safe": 2691}, "MTSS": {"flat": 2536, "safe": 3163}, "NVTK": {"flat": 2584, "safe": 3142}, "OGKB": {"flat": 2789, "safe": 2934}, "PHOR": {"flat": 2482, "safe": 3228}, "RTKM": {"flat": 2723, "safe": 3002}, "SBER": {"flat": 2570, "safe": 3156}, "TATN": {"flat": 2433, "safe": 3293}, "VTBR": {"flat": 2874, "safe": 2852}}
Бары, снятые unit-маской фазы: {"anchor": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}, "teacher": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug49.json.
outer A/T structural desired diagnostics; anchor retains two internal books; no book P&L sum or standalone anchor monetary verdict; unit rejection is not alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book     year  phase  days  new  lost
anchor   2015    147  2408    0     0
anchor   2016    139  2669    0     0
anchor   2017    140  2051    0     0
anchor   2018    141  2094    0     0
anchor   2019    145  2400    0     0
anchor   2020    129  2389    0     0
anchor   2021    142  2036    0     0
teacher  2015    187  2509  244   143
teacher  2016    173  2737  225   157
teacher  2017    177  2146  260   165
teacher  2018    176  2196  235   133
teacher  2019    176  2520  256   136
teacher  2020    174  2533  308   164
teacher  2021    167  2186  247    97
```
События и flags: {"AFLT": {"teacher_safe": 3027}, "ALRS": {"teacher_safe": 3230}, "HYDR": {"teacher_safe": 2922}, "IRAO": {"teacher_safe": 2919}, "LKOH": {"teacher_safe": 3221}, "LSRG": {"teacher_safe": 2925}, "MGNT": {"teacher_safe": 3063}, "MOEX": {"teacher_safe": 3111}, "MTLR": {"teacher_safe": 2691}, "MTSS": {"teacher_safe": 3163}, "NVTK": {"teacher_safe": 3142}, "OGKB": {"teacher_safe": 2934}, "PHOR": {"teacher_safe": 3228}, "RTKM": {"teacher_safe": 3002}, "SBER": {"teacher_safe": 3156}, "TATN": {"teacher_safe": 3293}, "VTBR": {"teacher_safe": 2852}}

raw; scale 5.666666666666667; books 2; live union 3; live per book [3, 3]
continuous source origin; original H1 phase/unit before exact actual membership; same legacy ownH4 source-event; frozen on foreign keys; shared C02 top3; one aggregate before cm/lag/fee; physical UTC completion not certified
Внутренние книги anchor: {"book_count": 2, "book_weights": [0.33333333333333337, 0.6666666666666666], "maxn": 3, "maxn_by_book": [3, 3]}
```
cap       stock%  sum%
desired  38.8889   100
held p   38.8889   100
held pp  38.8889   100
```
```
book  live  reviews     turn    empty
1        3       84  0.43254  0.46429
2        3       84  0.43254  0.46429
```
Commission% 7.700000000000001; base correlation 0.9184023028996848; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 52.21764705882353
```
ticker  live.days  orig.WR%
AFLT          290      51.7
ALRS          168      54.8
HYDR           42      54.8
IRAO          118      53.4
LKOH          269      53.2
LSRG          139      50.4
MGNT           51      45.1
MOEX           99      48.5
MTLR           48      62.5
MTSS          167      53.3
NVTK          336      52.1
OGKB          174      54.6
PHOR          252      50.4
RTKM          120      48.3
SBER          266      51.1
TATN          256      53.5
VTBR          116        50
```
Причины состояний: {"AFLT": {"flat": 2699, "safe": 3027}, "ALRS": {"flat": 2496, "safe": 3230}, "HYDR": {"flat": 2804, "safe": 2922}, "IRAO": {"flat": 2753, "safe": 2919}, "LKOH": {"flat": 2505, "safe": 3221}, "LSRG": {"flat": 2763, "safe": 2925}, "MGNT": {"flat": 2663, "safe": 3063}, "MOEX": {"flat": 2615, "safe": 3111}, "MTLR": {"flat": 3035, "safe": 2691}, "MTSS": {"flat": 2536, "safe": 3163}, "NVTK": {"flat": 2584, "safe": 3142}, "OGKB": {"flat": 2789, "safe": 2934}, "PHOR": {"flat": 2482, "safe": 3228}, "RTKM": {"flat": 2723, "safe": 3002}, "SBER": {"flat": 2570, "safe": 3156}, "TATN": {"flat": 2433, "safe": 3293}, "VTBR": {"flat": 2874, "safe": 2852}}
Бары, снятые unit-маской фазы: {"anchor": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}, "teacher": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug49.json.
outer A/T structural desired diagnostics; anchor retains two internal books; no book P&L sum or standalone anchor monetary verdict; unit rejection is not alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book     year  phase  days  new  lost
anchor   2015    147  2408    0     0
anchor   2016    139  2669    0     0
anchor   2017    140  2051    0     0
anchor   2018    141  2094    0     0
anchor   2019    145  2400    0     0
anchor   2020    129  2389    0     0
anchor   2021    142  2036    0     0
teacher  2015    187  2509  244   143
teacher  2016    173  2737  225   157
teacher  2017    177  2146  260   165
teacher  2018    176  2196  235   133
teacher  2019    176  2520  256   136
teacher  2020    174  2533  308   164
teacher  2021    167  2186  247    97
```
События и flags: {"AFLT": {"teacher_safe": 3027}, "ALRS": {"teacher_safe": 3230}, "HYDR": {"teacher_safe": 2922}, "IRAO": {"teacher_safe": 2919}, "LKOH": {"teacher_safe": 3221}, "LSRG": {"teacher_safe": 2925}, "MGNT": {"teacher_safe": 3063}, "MOEX": {"teacher_safe": 3111}, "MTLR": {"teacher_safe": 2691}, "MTSS": {"teacher_safe": 3163}, "NVTK": {"teacher_safe": 3142}, "OGKB": {"teacher_safe": 2934}, "PHOR": {"teacher_safe": 3228}, "RTKM": {"teacher_safe": 3002}, "SBER": {"teacher_safe": 3156}, "TATN": {"teacher_safe": 3293}, "VTBR": {"teacher_safe": 2852}}
### G49A04

```
metric               dv       raw
Sharpe            1.082     0.798
ret.cal%        23.7685   19.1162
exposure%       61.5765      61.3
trades/y        11.7086   11.5556
DD%            -20.2388  -22.2288
orig17%         52.4118   52.1647
active%         52.4118   52.1647
half1             0.992     0.919
half2             1.313     0.601
next              1.121     0.838
port.DD%         -17.66    -17.66
orig.measure%         0   13.2609
orig.K%               0   12.4638
next.ret.cal%   24.5328   19.8776
```

Допуск: True; 

dv; scale 5.666666666666667; books 2; live union 3; live per book [3, 3]
continuous source origin; original H1 phase/unit before exact actual membership; same legacy ownH4 source-event; frozen on foreign keys; shared C02 top3; one aggregate before cm/lag/fee; physical UTC completion not certified
Внутренние книги anchor: {"book_count": 2, "book_weights": [0.33333333333333337, 0.6666666666666666], "maxn": 3, "maxn_by_book": [3, 3]}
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
Commission% 10.64537037037037; base correlation 0.9340580439795919; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 52.411764705882355
```
ticker  live.days  orig.WR%
AFLT          290      52.4
ALRS          168      54.8
HYDR           57      54.4
IRAO          118      52.5
LKOH          269      53.9
LSRG          139      49.6
MGNT           51      45.1
MOEX          107      49.5
MTLR           48      62.5
MTSS          178      53.9
NVTK          336        53
OGKB          174      55.7
PHOR          252      50.4
RTKM          120      48.3
SBER          266      51.5
TATN          256      53.5
VTBR          116        50
```
Причины состояний: {"AFLT": {"flat": 2699, "safe": 3027}, "ALRS": {"flat": 2496, "safe": 3230}, "HYDR": {"flat": 2804, "safe": 2922}, "IRAO": {"flat": 2753, "safe": 2919}, "LKOH": {"flat": 2505, "safe": 3221}, "LSRG": {"flat": 2763, "safe": 2925}, "MGNT": {"flat": 2663, "safe": 3063}, "MOEX": {"flat": 2615, "safe": 3111}, "MTLR": {"flat": 3035, "safe": 2691}, "MTSS": {"flat": 2536, "safe": 3163}, "NVTK": {"flat": 2584, "safe": 3142}, "OGKB": {"flat": 2789, "safe": 2934}, "PHOR": {"flat": 2482, "safe": 3228}, "RTKM": {"flat": 2723, "safe": 3002}, "SBER": {"flat": 2570, "safe": 3156}, "TATN": {"flat": 2433, "safe": 3293}, "VTBR": {"flat": 2874, "safe": 2852}}
Бары, снятые unit-маской фазы: {"anchor": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}, "teacher": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug49.json.
outer A/T structural desired diagnostics; anchor retains two internal books; no book P&L sum or standalone anchor monetary verdict; unit rejection is not alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book     year  phase  days  new  lost
anchor   2015    147  2408    0     0
anchor   2016    139  2669    0     0
anchor   2017    140  2051    0     0
anchor   2018    141  2094    0     0
anchor   2019    145  2400    0     0
anchor   2020    129  2389    0     0
anchor   2021    142  2036    0     0
teacher  2015    187  2509  244   143
teacher  2016    173  2737  225   157
teacher  2017    177  2146  260   165
teacher  2018    176  2196  235   133
teacher  2019    176  2520  256   136
teacher  2020    174  2533  308   164
teacher  2021    167  2186  247    97
```
События и flags: {"AFLT": {"teacher_safe": 3027}, "ALRS": {"teacher_safe": 3230}, "HYDR": {"teacher_safe": 2922}, "IRAO": {"teacher_safe": 2919}, "LKOH": {"teacher_safe": 3221}, "LSRG": {"teacher_safe": 2925}, "MGNT": {"teacher_safe": 3063}, "MOEX": {"teacher_safe": 3111}, "MTLR": {"teacher_safe": 2691}, "MTSS": {"teacher_safe": 3163}, "NVTK": {"teacher_safe": 3142}, "OGKB": {"teacher_safe": 2934}, "PHOR": {"teacher_safe": 3228}, "RTKM": {"teacher_safe": 3002}, "SBER": {"teacher_safe": 3156}, "TATN": {"teacher_safe": 3293}, "VTBR": {"teacher_safe": 2852}}

raw; scale 5.666666666666667; books 2; live union 3; live per book [3, 3]
continuous source origin; original H1 phase/unit before exact actual membership; same legacy ownH4 source-event; frozen on foreign keys; shared C02 top3; one aggregate before cm/lag/fee; physical UTC completion not certified
Внутренние книги anchor: {"book_count": 2, "book_weights": [0.33333333333333337, 0.6666666666666666], "maxn": 3, "maxn_by_book": [3, 3]}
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
Commission% 10.470370370370372; base correlation 0.9182747027000979; exact duplicate False
Без бумаг с менее 30 днями — только диагностика: 52.16470588235295
```
ticker  live.days  orig.WR%
AFLT          290      51.7
ALRS          168      54.8
HYDR           42      54.8
IRAO          118      52.5
LKOH          269      53.5
LSRG          139      49.6
MGNT           51      45.1
MOEX           99      48.5
MTLR           48      62.5
MTSS          167      53.9
NVTK          336      52.4
OGKB          174      54.6
PHOR          252      50.4
RTKM          120      48.3
SBER          266      51.1
TATN          256      53.1
VTBR          116        50
```
Причины состояний: {"AFLT": {"flat": 2699, "safe": 3027}, "ALRS": {"flat": 2496, "safe": 3230}, "HYDR": {"flat": 2804, "safe": 2922}, "IRAO": {"flat": 2753, "safe": 2919}, "LKOH": {"flat": 2505, "safe": 3221}, "LSRG": {"flat": 2763, "safe": 2925}, "MGNT": {"flat": 2663, "safe": 3063}, "MOEX": {"flat": 2615, "safe": 3111}, "MTLR": {"flat": 3035, "safe": 2691}, "MTSS": {"flat": 2536, "safe": 3163}, "NVTK": {"flat": 2584, "safe": 3142}, "OGKB": {"flat": 2789, "safe": 2934}, "PHOR": {"flat": 2482, "safe": 3228}, "RTKM": {"flat": 2723, "safe": 3002}, "SBER": {"flat": 2570, "safe": 3156}, "TATN": {"flat": 2433, "safe": 3293}, "VTBR": {"flat": 2874, "safe": 2852}}
Бары, снятые unit-маской фазы: {"anchor": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}, "teacher": {"AFLT": 0, "ALRS": 0, "HYDR": 0, "IRAO": 0, "LKOH": 0, "LSRG": 0, "MGNT": 0, "MOEX": 0, "MTLR": 0, "MTSS": 0, "NVTK": 0, "OGKB": 0, "PHOR": 0, "RTKM": 0, "SBER": 0, "TATN": 0, "VTBR": 0}}
Unit-маски пересмотров и составы книг по датам сохранены в vol_krug49.json.
outer A/T structural desired diagnostics; anchor retains two internal books; no book P&L sum or standalone anchor monetary verdict; unit rejection is not alpha

Структурные фазы и бумаго-дни до аллокации, не прибыль книг:
```
book     year  phase  days  new  lost
anchor   2015    147  2408    0     0
anchor   2016    139  2669    0     0
anchor   2017    140  2051    0     0
anchor   2018    141  2094    0     0
anchor   2019    145  2400    0     0
anchor   2020    129  2389    0     0
anchor   2021    142  2036    0     0
teacher  2015    187  2509  244   143
teacher  2016    173  2737  225   157
teacher  2017    177  2146  260   165
teacher  2018    176  2196  235   133
teacher  2019    176  2520  256   136
teacher  2020    174  2533  308   164
teacher  2021    167  2186  247    97
```
События и flags: {"AFLT": {"teacher_safe": 3027}, "ALRS": {"teacher_safe": 3230}, "HYDR": {"teacher_safe": 2922}, "IRAO": {"teacher_safe": 2919}, "LKOH": {"teacher_safe": 3221}, "LSRG": {"teacher_safe": 2925}, "MGNT": {"teacher_safe": 3063}, "MOEX": {"teacher_safe": 3111}, "MTLR": {"teacher_safe": 2691}, "MTSS": {"teacher_safe": 3163}, "NVTK": {"teacher_safe": 3142}, "OGKB": {"teacher_safe": 2934}, "PHOR": {"teacher_safe": 3228}, "RTKM": {"teacher_safe": 3002}, "SBER": {"teacher_safe": 3156}, "TATN": {"teacher_safe": 3293}, "VTBR": {"teacher_safe": 2852}}

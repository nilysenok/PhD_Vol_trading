# Round 43: outcome information available at forecast date

Three fixed rules, no selection on full or 2019. All six
targets remain unmet. G28 and other candidates remain.

```
h                    1        5        22
period pravilo
T2019  H43_F   0.272932 0.378414 0.423286
       H43_G   0.272932 0.378411 0.423182
       H43_T   0.272932 0.378404 0.422584
full   H43_F   0.349571 0.632578 0.831964
       H43_G   0.349571 0.632574 0.831845
       H43_T   0.349571 0.632570 0.831584
```

The extended period through 03.02.2026 is included in REZ.
Year and security tables, RMSE/MAE, DM-NW and Holm3/9,
and three frozen benchmarks are saved alongside it.
Strategy rows: data/regen/gl3v_gibrid/krug_43/ .

Prices are strictly before forecast date. DPS and prices
share adjusted units. Only weekday date approximations
are used, with settlement regime based on forecast date.
Future actual tp and gap never enter the signal.
The 80 recommendation sample is incomplete; cancelled
and changed recommendations are retained.

Before its own outcome is known: Beta(1,1) probability
from previous published outcomes, either pooled or by
security, or fixed probability1. After publication,
approved means weight1 and all other outcomes weight0.
Future statuses do not enter probability estimation.

36 evaluated numbers; full/2019: three rule-period pairs
and nine numbers each. Cards committed b7aee4b14 before
calculation. No component retraining, holdout access,
or dissertation changes. Future status and price
mutations preserve past forecasts.
CHECK: python3 -m models_v2.gl3v.gibrid.krug42_44 43 --check
BENCH: python3 -m models_v2.gl3v.gibrid.krug36_38_bench 43 --check
Independent verification is completing.

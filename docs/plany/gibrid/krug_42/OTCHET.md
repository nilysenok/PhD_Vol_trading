# Round 42: outcome information available at forecast date

Three fixed rules, no selection on full or 2019. All six
targets remain unmet. G28 and other candidates remain.

```
h                    1        5        22
period pravilo
T2019  H42_H   0.272746 0.379786 0.422455
       H42_L   0.272965 0.380103 0.422455
       H42_S   0.272932 0.380071 0.422455
full   H42_H   0.349778 0.632918 0.835554
       H42_L   0.349743 0.633028 0.835554
       H42_S   0.349719 0.632989 0.835554
```

The extended period through 03.02.2026 is included in REZ.
Year and security tables, RMSE/MAE, DM-NW and Holm3/9,
and three frozen benchmarks are saved alongside it.
Strategy rows: data/regen/gl3v_gibrid/krug_42/ .

Prices are strictly before forecast date. DPS and prices
share adjusted units. Only weekday date approximations
are used, with settlement regime based on forecast date.
Future actual tp and gap never enter the signal.
The 80 recommendation sample is incomplete; cancelled
and changed recommendations are retained.

Only already published unmodified approval activates
the signal. The three forms are squared yield, squared
log gap, and half squared yield. On h22 approval arrives
too late; forecasts remain unchanged.

36 evaluated numbers; full/2019: three rule-period pairs
and nine numbers each. Cards committed b7aee4b14 before
calculation. No component retraining, holdout access,
or dissertation changes. Future status and price
mutations preserve past forecasts.
CHECK: python3 -m models_v2.gl3v.gibrid.krug42_44 42 --check
BENCH: python3 -m models_v2.gl3v.gibrid.krug36_38_bench 42 --check
Independent verification is completing.

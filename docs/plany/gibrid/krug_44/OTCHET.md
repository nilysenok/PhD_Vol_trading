# Round 44: outcome information available at forecast date

Three fixed rules, no selection on full or 2019. All six
targets remain unmet. G28 and other candidates remain.

```
h                    1        5        22
period pravilo
T2019  H44_W50 0.272772 0.378894 0.422545
       H44_W67 0.267874 0.372691 0.414078
       H44_W75 0.265623 0.370067 0.411608
full   H44_W50 0.351557 0.633292 0.835312
       H44_W67 0.344018 0.621999 0.832186
       H44_W75 0.341659 0.617556 0.832928
```

The extended period through 03.02.2026 is included in REZ.
Year and security tables, RMSE/MAE, DM-NW and Holm3/9,
and three frozen benchmarks are saved alongside it.
Strategy rows: data/regen/gl3v_gibrid/krug_44/ .

Prices are strictly before forecast date. DPS and prices
share adjusted units. Only weekday date approximations
are used, with settlement regime based on forecast date.
Future actual tp and gap never enter the signal.
The 80 recommendation sample is incomplete; cancelled
and changed recommendations are retained.

Fixed LightGBM weights1/2,2/3,3/4 with K14. Before
outcome weight1; after outcome retain approved signals
and stop other outcomes. Unlike round41, an approval
continues the signal.

36 evaluated numbers; full/2019: three rule-period pairs
and nine numbers each. Cards committed b7aee4b14 before
calculation. No component retraining, holdout access,
or dissertation changes. Future status and price
mutations preserve past forecasts.
CHECK: python3 -m models_v2.gl3v.gibrid.krug42_44 44 --check
BENCH: python3 -m models_v2.gl3v.gibrid.krug36_38_bench 44 --check
Independent verification is completing.

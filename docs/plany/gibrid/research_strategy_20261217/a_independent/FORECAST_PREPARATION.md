# Independent all54 forecast verification preparation

The invented 13-prefix / 18-block / 54-delivery pipeline passes under `-W error`. No real source, fit or forecast numerical arrays were read in this preparation. The checker reuses the already validated own filter, decoder and random-target integrator; it invokes no optimizer.

Before any decoder or source reader, the root-authorized caller verifies committed own code, exact training/fit/forecast receipt SHA, all mapped fit/result hashes, then all 72 civil/native packet hashes. Old training authority IDs are linked to new POLISH1 IDs by each cut, past digest, and exact 18-scope mapping. Target/Y arrays are never requested; invented packets include forbidden object Y arrays to test opacity.

One physical date/ticker/rv projection covers 2014-06-09 through 2018-12-31. The cut-frozen c, counts and pi must agree with own and primary records. At issue, own STATE9 assimilates only raw days strictly before the origin. All civil origins are computed independently of native row presence. It compares primary-theta own filtering/integration and independently trained-law predictions separately, with absolute AND relative forecast limits 1e-11. State matrices retain the first-cut absolute 1e-11 criterion. Native forecasts must be the exact horizon-specific civil projection at independently qualified query dates. Both random-target integrations retain fixed absolute/relative tail limits 1e-13 and maximum10000days.

A first failed comparison writes its report and STOP without changing tolerances or saved models. Successful completion writes TRAIN_VALIDATION.json and FORECAST_VALIDATION.json with the required NEW fit/forecast receipt hashes, exact13 new prefix keys, exact54 deliveries, and independent_training_performed=true. These technical proofs do not grant quality/final access or promote a model.

```sh
python3 -W error -m docs.plany.gibrid.research_strategy_20261217.a_independent.train_forecast --root-authorized --out NEW_OUT --train-receipt OWN_TRAIN_RECEIPT --train-sha256 OWN_TRAIN_SHA --fit-receipt NEW_POLISH1_FIT_RECEIPT --fit-sha256 NEW_FIT_SHA --forecast-receipt NEW_POLISH1_FORECAST_RECEIPT --forecast-sha256 NEW_FORECAST_SHA
```

The optional `--fixed-theta-only` mode uses no TRAIN receipt or independent trained theta. It runs the same complete 13-prefix / 18-civil / 54-native primary-theta state/forecast checks and writes only FORECAST_VALIDATION.json with independent_training_performed=false and full_prediction_comparison_passed=false. It cannot certify training or release quality. Omit the train-receipt/train-sha256 arguments in that mode. The invented test uses a nonexistent TRAIN path to verify the separation.

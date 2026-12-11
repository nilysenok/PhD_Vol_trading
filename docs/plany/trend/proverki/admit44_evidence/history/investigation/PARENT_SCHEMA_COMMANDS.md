# Parent schema-only RED/GREEN

No real parquet/model/U6 imports: isolated actual reader AST +fake frames.
Expected SHA256:
- schema_beforefix/saved44.py:66af451cd6d6068740441a7486d81f35f0dd2162563a29cb07747d9c05279125
- saved44.py:8cbf528add4ee436e155c31cebf1e09ba797c53073780d4908fe41450f87f175
- investigation/test_historical_schema.py:ff675126ff6134d81f1773a671a87ce6803e7803e63619204092053ec76755c0
- PINS.json:94cbdcb9d30b2074196134473bfa4aeb21d9f24a56938e120c970011b61bfbf6

RED expected pytest exit1:1historicalcontractfail12passed:

```sh
AUDIT44_SAVED_SOURCE=/tmp/trend44_admit/schema_beforefix/saved44.py \
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest \
 /tmp/trend44_admit/investigation/test_historical_schema.py -q \
 --basetemp=/tmp/trend44_admit_parent_schema_red_tmp \
 > /tmp/trend44_admit_parent_schema_red.log 2>&1
```

GREEN expected pytest exit0:13passed:

```sh
AUDIT44_SAVED_SOURCE=/tmp/trend44_admit/saved44.py \
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest \
 /tmp/trend44_admit/investigation/test_historical_schema.py -q \
 --basetemp=/tmp/trend44_admit_parent_schema_green_tmp \
 > /tmp/trend44_admit_parent_schema_green.log 2>&1
```

current read_path source definition byte-exact до/после; никакого scale
default/fallback. Parent numerical run3 GO остаётся отдельным решением.

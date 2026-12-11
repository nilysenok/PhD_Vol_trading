# Parent scalar-only RED-before / GREEN-after

Без rawmarket/model/own-module imports: тест читает AST expression как текст
и использует только4 зафиксированных scalar inputs из run1 investigation.
Финансовый EPS1e-8/ret252/cash не менялся. Diff ровноодна projection строка.

Expected SHA:
- representation_beforefix/own44_metrics.py 8ffc81a390a08431745a28d1eee29ad4b5976c06b1b3a9acbc02037cd8066903
- own44_metrics.py a0c47c67ce48f21a3020cda0f2343195b2835351c3d3940095bd2fab9c74997e
- investigation/test_calendar_projection.py 59c6fb902c0c902a17ecd15b600d5ba9c70612c47533a5b17387234096872da1
- PINS.json 1e698477c569d625dde3f9be58d856e2529b2c1890a32f2b8b75a69a0b5fe2a3

RED expected pytest exit1:2projectionfail +2negativewrongvaluepass:

```sh
AUDIT44_METRIC_SOURCE=/tmp/trend44_admit/representation_beforefix/own44_metrics.py \
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest \
 /tmp/trend44_admit/investigation/test_calendar_projection.py -q \
 --basetemp=/tmp/trend44_admit_parent_precision_red_tmp \
 > /tmp/trend44_admit_parent_precision_red.log 2>&1
```

GREEN expected pytest exit0:4passed:

```sh
AUDIT44_METRIC_SOURCE=/tmp/trend44_admit/own44_metrics.py \
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest \
 /tmp/trend44_admit/investigation/test_calendar_projection.py -q \
 --basetemp=/tmp/trend44_admit_parent_precision_green_tmp \
 > /tmp/trend44_admit_parent_precision_green.log 2>&1
```

Исходные independent calendar_projection_red/green.log сохраняются.
Numerical retry ещё НЕ разрешён этими scalar-only командами.

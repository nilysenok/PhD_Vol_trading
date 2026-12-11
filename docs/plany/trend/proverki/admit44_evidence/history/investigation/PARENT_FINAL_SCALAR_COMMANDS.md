# Итоговый parent scalar RED-before / GREEN-after

Только AST isolated actual expressions/functions; raw/model/У6 imports или
расчётов нет. No numerical retry GO в этих командах. Assertions не менять.

Expected source/test SHA256:
- oldmetrics representation_beforefix/own44_metrics.py:8ffc81a390a08431745a28d1eee29ad4b5976c06b1b3a9acbc02037cd8066903
- newmetrics own44_metrics.py:a0c47c67ce48f21a3020cda0f2343195b2835351c3d3940095bd2fab9c74997e
- oldsaved token_beforefix/saved44.py:cbca0b5153121dcf9723ee54a51a17df7491848b5f2dad97a5a2e90a03835a46
- newsaved saved44.py:66af451cd6d6068740441a7486d81f35f0dd2162563a29cb07747d9c05279125
- test_calendar_projection.py:59c6fb902c0c902a17ecd15b600d5ba9c70612c47533a5b17387234096872da1
- test_ret_k_token.py:7fca31cf026fdd59fe5154d3a2f670b858741f32b1f4579e0f904bf194d8d57c
- PINS.json:b52962691384240d13d0801a0e65999ffae53ae711389bfe58cf89dcf72b76d7
- unchanged own44_core.py:e1ca1f0472a06b4254d949faa7ce384bd8e69ecf5cc6194d484baa8ddefbbe24
- unchanged proverka44.py:8a482a933c0b6f95bf0e995bc8a26d09372c9a8db0f00cae5f261c072d34111c

RED expected pytest exit1:3failed7passed (knownprojection2 +adjacenttoken1).

```sh
AUDIT44_METRIC_SOURCE=/tmp/trend44_admit/representation_beforefix/own44_metrics.py \
AUDIT44_SAVED_SOURCE=/tmp/trend44_admit/token_beforefix/saved44.py \
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest \
 /tmp/trend44_admit/investigation/test_calendar_projection.py \
 /tmp/trend44_admit/investigation/test_ret_k_token.py -q \
 --basetemp=/tmp/trend44_admit_parent_final_scalar_red_tmp \
 > /tmp/trend44_admit_parent_final_scalar_red.log 2>&1
```

GREEN expected pytest exit0:10passed, включаяwrong1/2quanta×обаsign.

```sh
AUDIT44_METRIC_SOURCE=/tmp/trend44_admit/own44_metrics.py \
AUDIT44_SAVED_SOURCE=/tmp/trend44_admit/saved44.py \
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest \
 /tmp/trend44_admit/investigation/test_calendar_projection.py \
 /tmp/trend44_admit/investigation/test_ret_k_token.py -q \
 --basetemp=/tmp/trend44_admit_parent_final_scalar_green_tmp \
 > /tmp/trend44_admit_parent_final_scalar_green.log 2>&1
```

Новыефиксированные4модуля и461input/source pins. ДругиеEPS1e-8, финансовые
формулы/ret252/rawcash/стратегия неизменны. Исторический run1STOP ивсеRED
сохраняются. Parent numerical output по отдельномуGO parent_result.json,
child result.json, обаexclusiveTMP. Первого результата послеrun1 не было.

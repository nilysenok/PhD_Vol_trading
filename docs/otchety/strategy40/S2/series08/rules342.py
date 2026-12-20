"""Inspect four already realized gaps. No hypothetical sale is included."""
import numpy as np
from . import horizon
from .horizon import FILES,VARIABLE,GROUPS,trade,conditional,condition_checks as checks,condition_power as power,CONDITIONAL as PAIRS


from decimal import Decimal,localcontext
from math import prod


@conditional
def choose(p,k,i,j,o,q,cost,cfg):
    first=p.open[i+1:i+5,j,1]
    if not np.isfinite(first).all():
        return 224
    last=[p.close[h,j,p.present[h,j]][-1] for h in range(i,i+4)]
    opens=[Decimal(str(v)) for v in first]
    end=[Decimal(str(v)) for v in last]
    with localcontext() as ctx:
        ctx.prec=96
        a,b=prod(opens),prod(end)
        day=Decimal(str(o))*prod(opens[:3])
        improving=all(opens[t]*end[t-1]>opens[t-1]*end[t] for t in (2,3))
        take=dict(A=a<b,B=a>b and b<day,C=improving)
        return 440 if take[k] else 224


def rules(p):
    return horizon.run(p,choose)


detail=horizon.detail

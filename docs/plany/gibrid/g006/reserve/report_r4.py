"""All contrasts and controls fixed by R4."""
from math import fsum
import numpy as np
import pandas as pd
from switch_r2 import loss
from bounds_r4 import MASS,NEW,REPEATS

GROUP = dict(A=['B_D','U_D'],B=['B_T','M0_T'],C=['W_E','T_S','R_E'])
PAIRS = sum(GROUP.values(),[])+['B_U','B_E','B_M0','T_W','S_E','T_E','M0_E']


def summarize(b):
    summary = []
    for period in ['all',2,3,4]:
        p = b if period=='all' else b[b.quarter==period]
        w = p.weight if period=='all' else p.quarter_weight
        np.testing.assert_allclose(fsum(w),1.,atol=1.e-12,rtol=0.)
        scores = {name:loss(p.rv/p[name]) for name in REPEATS+NEW}
        def avg(x):
            if not np.isfinite(x).all():
                raise ValueError('nonfinite summary')
            return fsum(w*x)
        row = dict(period=period,n=len(p))
        row.update({name:avg(v) for name,v in scores.items()})
        row.update({name:avg(p[name]) for name in MASS})
        delta = {}
        for pair in PAIRS:
            left,right = pair.split('_')
            delta[pair] = scores[left]-scores[right]
            row[pair] = avg(delta[pair])
        row['J'] = row['W_E']-row['T_S']
        np.testing.assert_allclose(delta['B_E'],delta['B_D']+delta['B_U'],atol=1e-10,rtol=0.)
        np.testing.assert_allclose([row['B_E'],row['J']],[row['B_D']+row['B_U'],row['S_E']-row['T_W']],
                                   atol=1e-10,rtol=0.)
        summary.append(row)
    s = pd.DataFrame(summary)
    tests = []
    for pair in PAIRS:
        group = next((name for name,includes in GROUP.items() if pair in includes),'secondary')
        gain = s.loc[s.period=='all',pair].item()
        nq = int(s.loc[s.period!='all',pair].gt(0).sum())
        tests.append(dict(group=group,pair=pair,gain=gain,positive_quarters=nq,
                          passed=gain>0 and nq>=2))
    t = pd.DataFrame(tests)
    registry = []
    for kind,names in [('new',NEW),('repeat',REPEATS)]:
        registry.extend(dict(period='val2018',h=22,kind=kind,rule=name,
                             score=s.loc[s.period=='all',name].item()) for name in names)
    return dict(summary=s,tests=t,registry=pd.DataFrame(registry))

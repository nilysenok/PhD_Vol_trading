"""M17 comparisons on a fixed sample. Minima for diagnostics only."""
import numpy as np
import pandas as pd
from cross_r3 import NEW,REPEATS,FLAGS,FORECASTS
from switch_r2 import loss

GROUP = dict(A=['D0_P00','F_P00','G_P00'],B=['P00_P10','W0_P10'],D=['P00_P01'])
PAIRS = sum(GROUP.values(),[])+['P01_P11','W1_P11','P10_P11','m0_m1']


def summarize(b):
    summary = []
    for period in ['all',2,3,4]:
        p = b if period=='all' else b[b.quarter==period]
        w = p.weight if period=='all' else p.quarter_weight
        np.testing.assert_allclose(w.sum(),1.,atol=1.e-12,rtol=0.)
        scores = {name:loss(p.rv/p[name]) for name in NEW+REPEATS}
        for j,fields in enumerate([['F','G'],FORECASTS]):
            g = p.rv.clip(lower=p[fields].min(axis=1),upper=p[fields].max(axis=1))
            scores[f'H{j}'] = loss(p.rv/g)
        def avg(x):
            if not np.isfinite(x).all():
                raise ValueError('nonfinite summary')
            return (w*x).sum()
        row = dict(period=period,n=len(p))
        row.update({name:avg(v) for name,v in scores.items()})
        row.update({name:avg(p[name]) for name in FLAGS})
        for pair in PAIRS:
            left,right = pair.split('_')
            row[pair] = avg(scores[left]-scores[right])
        row['interaction'] = row['P01_P11']-row['P00_P10']
        np.testing.assert_allclose(row['interaction'],row['P10_P11']-row['P00_P01'],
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
    for kind,names in [('new',NEW),('repeat',REPEATS),('diagnostic',['H0','H1'])]:
        registry.extend(dict(period='val2018',h=22,kind=kind,rule=name,
                             score=s.loc[s.period=='all',name].item()) for name in names)
    return dict(summary=s,tests=t,registry=pd.DataFrame(registry))

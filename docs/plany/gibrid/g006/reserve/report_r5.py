"""M17 and per-name effects of one-sided release. No selection."""
from math import fsum
import numpy as np
import pandas as pd
from personal_r5 import MODELS,SHIFTS
from switch_r2 import loss

GROUP = dict(A=['T_D','B_D'],B=['B_ZG','T_ZG'],C=['A_T','Xmean_T'])
PRIMARY = sum(GROUP.values(),[])
PAIRS = PRIMARY+['B_T','A_D','D_ZG']
CONTRASTS = [f'{x}_{m}' for m in 'MC' for x in PRIMARY]


def direct(b,m):
    values = []
    for _,p in b.groupby('quarter'):
        if p.ticker.nunique()!=17 or not p.groupby('ticker').t.nunique().eq(1).all():
            raise ValueError('frozen amplitudes')
        all_scores = []
        for i,x in p.groupby('ticker').t.first().items():
            f = p[m].clip(lower=p.L0*np.exp(-x),upper=p.U0)
            all_scores.append(loss(p.rv/f).where(p.ticker!=i,0.))
        values.append(sum(all_scores)/16)
    return pd.concat(values).reindex(b.index)


def fields(b):
    losses = {name:loss(b.rv/b[name]) for name in MODELS}
    effects = {}
    mass = dict(Z=b.Z)
    for m in 'MC':
        avg = sum(losses[f'{key}_{m}'] for key in SHIFTS)/16
        np.testing.assert_allclose(avg,direct(b,m),rtol=0.,atol=1.e-10)
        losses[f'Xmean_{m}'] = avg
        for name in PAIRS:
            left,right = name.split('_')
            effects[f'{name}_{m}'] = losses[f'{left}_{m}']-losses[f'{right}_{m}']
        changed = b[f'B_{m}'].ne(b[f'T_{m}'])
        mass[f'changed_in_{m}'] = changed&b.Z
        mass[f'changed_out_{m}'] = changed&~b.Z
        bt = effects[f'B_T_{m}']
        for field,ref in [('B_ZG',bt*b.Z),('T_ZG',-bt*(~b.Z))]:
            np.testing.assert_allclose(effects[f'{field}_{m}'],ref,atol=1e-10,rtol=0.)
    for v in 'BTD':
        effects[f'{v}_C_{v}_M'] = losses[f'{v}_C']-losses[f'{v}_M']
    return pd.DataFrame({**mass,**losses,**effects})


def summarize(b):
    data = fields(b)
    if not np.isfinite(data).all(axis=None):
        raise ValueError('nonfinite')
    rows,names = [],[]
    for period in ['all',2,3,4]:
        p = b if period=='all' else b[b.quarter==period]
        w = p.weight if period=='all' else p.quarter_weight
        np.testing.assert_allclose(fsum(w),1.,atol=1.e-12,rtol=0.)
        x = data.loc[p.index]
        row = dict(period=period,n=len(p))
        row.update({name:fsum(w*x[name]) for name in x.columns})
        for m in 'MC':
            bt = x[f'B_T_{m}']
            for field,ref in [('B_ZG',bt*p.Z),('T_ZG',-bt*(~p.Z))]:
                np.testing.assert_allclose(row[f'{field}_{m}'],fsum(w*ref),atol=1e-10,rtol=0.)
        rows.append(row)
        for ticker,group in p.groupby('ticker'):
            means = {name:fsum(data.loc[group.index,name])/len(group) for name in CONTRASTS}
            names.append(dict(period=period,ticker=ticker,n=len(group),**means))
    summary = pd.DataFrame(rows)
    stock = pd.DataFrame(names)
    all_names = stock[stock.period=='all']
    tests = []
    for h,group in GROUP.items():
        for m in 'MC':
            for pair in group:
                key = f'{pair}_{m}'
                gain = rows[0][key]
                positive = sum(r[key]>0 for r in rows[1:])
                ng = int(all_names[key].gt(0).sum()) if pair=='Xmean_T' else None
                tests.append(dict(group=h,pair=key,gain=gain,positive_quarters=positive,
                                  positive_names=ng,passed=gain>0 and positive>=2 and (ng is None or ng>=9)))
    registry = []
    for key in MODELS+['Xmean_M','Xmean_C']:
        kind = 'repeat' if key in ['B_M','D_M'] else ('diagnostic' if key.startswith('Xmean') else 'new')
        registry.append(dict(period='val2018',h=22,kind=kind,rule=key,score=rows[0][key]))
    return dict(summary=summary,names=stock,tests=pd.DataFrame(tests),registry=pd.DataFrame(registry))

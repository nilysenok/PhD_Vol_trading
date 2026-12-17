"""Literal legacy M17 metrics with26 rules; target-free contrast support."""
from hashlib import sha256
import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid.options_quality_math841 import RULES as OLD24
from models_v2.gl3v.gibrid.screen591 import evaluate,metrics

RULES=OLD24+('DYN842_D','DYN842_J');CANDIDATE='DYN842_J'
REFS=tuple(r for r in RULES if r not in ('B',CANDIDATE))


def support(forecasts,lj,active,fitted):
    if forecasts.shape[0]!=2 or forecasts.shape[1:]!=lj.shape or lj.shape[1]!=17 or active.shape!=(17,):
        raise ValueError('842_SUPPORT_SHAPE')
    valid=np.isfinite(forecasts).all(0)&(forecasts>0).all(0)&np.isfinite(lj)&(lj>0)
    different=np.zeros(lj.shape,bool)
    if fitted:
        different[valid]=(abs(np.log(forecasts[1][valid]/forecasts[0][valid]))>1e-12)&(abs(np.log(forecasts[1][valid]/lj[valid]))>1e-12)
    counts=different.sum(0);qualified=(counts>=22)&active
    return dict(counts=counts.tolist(),active_names=int(qualified.sum()),active=int(qualified.sum()>=9),fitted=bool(fitted))


def support_gates(rows):
    gates=[]
    for tag in ('full','T2019'):
        for h in (1,5,22):
            own=[r for r in rows if r['branch']==tag and r['h']==h]
            quarters=[r for r in own if 'Q' in r['block']];outer=next(r for r in own if 'Q' not in r['block'])
            wins=sum(r['active'] for r in quarters)
            gates.append(dict(branch=tag,h=h,quarters=wins,total_quarters=len(quarters),outer=outer['active'],
                passed=int(4*wins>=3*len(quarters) and outer['active'])))
    return gates


def score(names,s,annual,y,forecasts,t):
    if tuple(forecasts)!=RULES or len(names)!=17 or y.shape!=(len(s),17):raise ValueError('842_EXACT26_GRID')
    for value in forecasts.values():
        if value.shape!=y.shape or not np.isfinite(value).all() or not (value>0).all():raise ValueError('842_FORECAST_DOMAIN')
    if not np.isfinite(y[y>0]).all():raise ValueError('842_ORIGINAL_TARGET_DOMAIN')
    hashes={k:sha256(np.ascontiguousarray(v,dtype='<f8').tobytes()).hexdigest() for k,v in forecasts.items()}
    rows=dict(ledger=[],groups=[]);evaluate(names,s,annual,y,forecasts,t,hashes,rows)
    if len(rows['ledger'])!=26:raise ValueError('842_LEDGER26')
    days=[]
    if annual:
        scale=17*(y>0).sum(0);candidate=metrics(y,forecasts[CANDIDATE])[0]
        for rule in REFS:
            gain=((metrics(y,forecasts[rule])[0]-candidate)/scale).sum(1)
            days.extend(dict(control=rule,date=str(d),gain=float(g)) for d,g in zip(s,gain))
    return rows,days,hashes


def decisions(ledger,groups,support_table):
    output=[]
    for (tag,h),rows in ledger.groupby(['branch','h']):
        flags=support_table[(support_table.branch==tag)&(support_table.h==h)].set_index('block').active.astype(bool)
        q=rows.pivot(index='block',columns='rule',values='loss')
        win=flags&(q[CANDIDATE]+1e-12<q[list(REFS)].min(axis=1))
        for metric in ('rmse','mae'):
            a=rows.pivot(index='block',columns='rule',values=metric)
            win&=(a[CANDIDATE]<=a.XP)&(a[CANDIDATE]<=a.L_J)
        by_name=groups[(groups.branch==tag)&(groups.h==h)&(groups.axis=='ticker')]
        a=by_name.pivot(index='key',columns='rule',values='dq')
        breadth=int((a[CANDIDATE]+1e-12<a[list(REFS)].min(axis=1)).sum())
        quarterly=win.index.str.contains('Q');wins,outer=int(win[quarterly].sum()),int(win[~quarterly].item())
        output.append(dict(branch=tag,h=h,rule=CANDIDATE,quarters=wins,total_quarters=int(quarterly.sum()),
            outer=outer,names=breadth,passed=int(4*wins>=3*quarterly.sum() and outer and breadth>=9)))
    return pd.DataFrame(output)

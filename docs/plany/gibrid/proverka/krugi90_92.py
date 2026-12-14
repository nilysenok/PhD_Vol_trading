"""Independent diagnostic lower bounds, never a forecasting rule."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('registry',Path(__file__).with_name('krugi45_47.py'))
registry=importlib.util.module_from_spec(spec);spec.loader.exec_module(registry)
ROOT=Path('docs/plany/gibrid');DATA=Path('data/regen/gl3v_gibrid')
RULES={90:('DAY','HALF','THIRD'),91:('POINT','WEEK','MONTH'),92:('POINT','WEEK','MONTH')}
KEY=['ticker','date','tp','rv']


@lru_cache(None)
def source(period,h):
    p=None;forecasts=[];events=[]
    for n,rules in {87:('FF','FB','PF'),88:('SOON','LATE','RAMP'),89:('CAP','ROOT','CROSS')}.items():
        for rule in rules:
            name=f'H{n}_{rule}';q=pd.read_parquet(DATA/f'krug_{n}'/f'{name}_{period}_h{h}.parquet',columns=KEY+['baseline','f_harj','D',name])
            if p is None:p=q[KEY+['baseline','f_harj']].copy()
            else:pd.testing.assert_frame_equal(p[KEY],q[KEY],check_exact=True)
            forecasts.append(q[name].to_numpy());events.append(q.D.gt(0).to_numpy())
    p['P']=np.mean(forecasts,axis=0);p['event']=np.any(events,axis=0)
    assert p.ticker.nunique()==17 and np.isfinite(p.P).all() and p.P.gt(0).all()
    return p


def free_rows(p,rule):
    event=p.event.to_numpy()
    if rule=='POINT':return event
    radius={'WEEK':7,'MONTH':31}[rule];out=np.zeros(len(p),bool)
    for ticker,ix in p.groupby('ticker').indices.items():
        dates=p.date.to_numpy(dtype='datetime64[D]')[ix];anchors=np.sort(dates[event[ix]])
        if len(anchors):
            place=anchors.searchsorted(dates);left=anchors[np.maximum(0,place-1)];right=anchors[np.minimum(len(anchors)-1,place)]
            out[ix]=(np.minimum(abs(dates-left),abs(dates-right)).astype(int)<=radius)
    return out


def bound(p,n,rule):
    counts=p.groupby('ticker').ticker.transform('size').to_numpy();weight=1/(17*counts)
    z=(p.rv/p.P).to_numpy();log=np.log(z);free=np.zeros(len(p),bool)
    if n in (91,92):free=free_rows(p,rule)
    active=~free
    if n==91:value=float(np.sum(weight[active]*np.expm1(log[active])-weight[active]*log[active]))
    else:
        ratio=(p.baseline/p.f_harj).to_numpy()
        groups=pd.DataFrame({'date':p.date,'bin':0})
        if n==90 and rule=='HALF':groups['bin']=(ratio>1).astype(int)
        elif n==90 and rule=='THIRD':groups['bin']=np.where(ratio<.9,0,np.where(ratio>1.1,2,1))
        value=0.
        for ix in groups.loc[active].groupby(['date','bin']).groups.values():
            ix=np.asarray(list(ix));w=weight[ix];r=z[ix];W=w.sum();c=np.dot(w,r)/W
            # Direct weighted QLIKE at the analytic optimum, no oracle prediction.
            centered=np.log(r)-np.log(c);direct=float(np.dot(w,np.expm1(centered)-centered))
            formula=float(W*np.log(c)-np.dot(w,np.log(r)))
            np.testing.assert_allclose(direct,formula,rtol=1e-10,atol=2e-15)
            value+=direct
    return value,int(free.sum())


def audit(n):
    root=ROOT/f'krug_{n}';table=pd.read_csv(root/'REZ.csv');maximum=0.
    for row in table.itertuples():
        period='full' if row.period=='full_bez2022' else row.period;p=source(period,row.h).copy()
        if row.period=='full_bez2022':p=p.loc[p.date.dt.year.ne(2022)].reset_index(drop=True)
        rule=row.pravilo.split('_',1)[1];value,free=bound(p,n,rule)
        np.testing.assert_allclose(value,row.m17,rtol=2e-11,atol=2e-14);assert free==row.free
        assert len(p)==row.n;maximum=max(maximum,abs(value-row.m17))
        if hasattr(row,'target'):
            target={'T2019':{1:.207,5:.293,22:.310}}.get(row.period,{1:.292,5:.469,22:.678})[row.h]
            assert row.target==target
            if hasattr(row,'gap'):np.testing.assert_allclose(row.gap,value-target,rtol=2e-10,atol=2e-14)
            if hasattr(row,'blocked'):assert row.blocked==(value>target+1e-10)
        if hasattr(row,'diagnostic_only'):assert row.diagnostic_only
    assert len(table)==36
    assert not (DATA/f'krug_{n}').exists(),'Diagnostic must not export forecasts'
    assert not (root/'ZNACH.csv').exists(),'No DM for an oracle lower bound'
    registry.audit_registry(n)
    print(n,'36 diagnostic bounds/free masks;maxdiff',maximum,'direct-loss/analytic formula/registry PASS',flush=True)


if __name__=='__main__':
    import sys
    for n in list(map(int,sys.argv[1:])) or [90,91,92]:audit(n)

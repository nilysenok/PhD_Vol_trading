"""Independent K36–38: features, rolling OLS, inference, and diagnostics."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd

_spec=importlib.util.spec_from_file_location('audit31',Path(__file__).with_name('krug31.py'))
old=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(old)
LAYERS={33:('r1','r5','acc'),34:('tail','share','spread'),35:('mean','median','breadth')}


def features(p,n):
    groups=p.groupby('ticker',sort=False).f
    r1=np.log(p.f/groups.shift(1))
    if n==33:
        out={'r1':r1,'r5':np.log(p.f/groups.shift(5)),'acc':r1-r1.groupby(p.ticker).shift(1)}
        coverage=p.groupby('date').f.transform('count')>=12
        return {k:v.where(coverage).to_numpy() for k,v in out.items()}
    out={k:np.full(len(p),np.nan) for k in LAYERS[n]}
    for _,g in p.groupby('date',sort=False):
        f=g.f[np.isfinite(g.f)].to_numpy()
        if len(f)<12:continue
        if n==34:
            top=sorted(f)[-3:]; med=np.median(f)
            for k,v in [('tail',np.log(np.mean(top)/med)),('share',sum(top)/sum(f)),('spread',np.log(max(f)/med))]:out[k][g.index]=v
        else:
            for index in g.index:
                others=r1.loc[g.index[g.index!=index]].dropna().to_numpy()
                if len(others)<11:continue
                for k,v in [('mean',np.mean(others)),('median',np.median(others)),('breadth',np.mean(others>0)-.5)]:out[k][index]=v
    return out


def fit(p,x):
    u=np.log(p.rv/p.f)
    t=pd.DataFrame({'tp':p.tp,'x':x,'u':u})
    t=t.loc[np.isfinite(t.x)&np.isfinite(t.u)]
    t=t.assign(xx=t.x*t.x,xu=t.x*t.u,n=1)
    table=t.groupby('tp')[['x','u','xx','xu','n']].sum().reindex(pd.DatetimeIndex(sorted(p.tp.unique()),name='tp'),fill_value=0).rolling(252,min_periods=1).sum()
    known=old.past_table(p,table)
    count=known.n.fillna(0).to_numpy()
    mx=(known.x/known.n).fillna(0).to_numpy(); mu=(known.u/known.n).fillna(0).to_numpy()
    variance=(known.xx/known.n).fillna(0).to_numpy()-mx*mx
    covariance=(known.xu/known.n).fillna(0).to_numpy()-mx*mu
    slope=np.divide(covariance,variance,out=np.zeros(len(p)),where=variance>1e-14).clip(-1,1)
    intercept=mu-slope*mx
    intercept[count<170]=0;slope[count<170]=0
    signal=np.clip(intercept+slope*np.nan_to_num(x),-np.log(2),np.log(2))
    signal[~np.isfinite(x)]=0
    return p.f.to_numpy()*np.exp(signal)


def reference(rows,n):
    p=rows.sort_values(['ticker','date']).reset_index(drop=True).copy();p['G28']=p.f
    for layer,x in features(p,n).items():
        p['x_'+layer]=x
        ctrl=pd.Series(x).groupby(p.ticker).shift(250).to_numpy()
        for suffix,values in [('',x),('_k',ctrl)]:p[f'G{n}_{layer}{suffix}']=fit(p,values)
    return p


def audit(n):
    root=Path('docs/plany/gibrid')/f'krug_{n}'
    data=Path('data/regen/gl3v_gibrid')/f'krug_{n}'
    scores=pd.read_csv(root/'REZ.csv').set_index(['h','period','pravilo'])
    tests=pd.read_csv(root/'ZNACH.csv').set_index(['h','period','pravilo'])
    decisions=pd.read_csv(root/'RESHENIE.csv').fillna('')
    frames={};checked=0;maximum=0.
    for h in (1,5,22):
        for period in ('full','T2019','extended'):
            saved=pd.read_parquet(data/f'PRED_{period}_h{h}.parquet')
            assert saved.date.max()<=pd.Timestamp('2026-02-03')
            assert saved.tp.max()<=pd.Timestamp('2026-02-03')
            own=reference(saved[['ticker','date','tp','f','rv','f_harj']],n)
            cols=[c for c in own if c.startswith(('x_',f'G{n}_'))]
            for col in cols:
                np.testing.assert_allclose(own[col],saved[col],rtol=1e-8,atol=1e-12,err_msg=f'{n}/{h}/{period}/{col}')
                maximum=max(maximum,float(np.nanmax(np.abs(own[col]-saved[col]))))
                checked+=len(own)
            frames[h,period]=own
        frames[h,'full_bez2022']=frames[h,'full'].loc[lambda p:p.date.dt.year.ne(2022)]
    names=['G28']+[f'G{n}_{a}{s}' for a in LAYERS[n] for s in ('','_k')]
    pvals={}
    for (h,period),p in frames.items():
        for name in names:
            key=(h,period,name)
            np.testing.assert_allclose(old.qlike(p,name),scores.loc[key,'m17'],rtol=1e-8,atol=1e-12)
            pvals[key]=old.pvalue(p,name,h)
            np.testing.assert_allclose(pvals[key],tests.loc[key,'p2'],rtol=1e-8,atol=1e-12)
            checked+=2
    for name in names:
        full=[(h,'full',name) for h in (1,5,22)]
        nine=[(h,p,name) for p in ('full','T2019','full_bez2022') for h in (1,5,22)]
        for keys,col in [(full,'p2_holm3'),(nine,'p2_holm9')]:
            np.testing.assert_allclose(old.holm([pvals[k] for k in keys]),[tests.loc[k,col] for k in keys],rtol=1e-8,atol=1e-12)
    assert decisions.winner.eq('G28').all()
    assert decisions.diagnostic_only.all()
    for row in decisions.itertuples():
        active=[h for h in (1,5,22) if np.any(np.abs(frames[h,'full'][row.pravilo]/frames[h,'full'].f-1)>1e-12)]
        def delta(h,p,control=False):
            return old.qlike(frames[h,p],row.pravilo+('_k' if control else ''))-old.qlike(frames[h,p],'G28')
        ok=bool(active and all(delta(h,'full')<0 and delta(h,'T2019')<=1e-12 and delta(h,'full',True)>=0 for h in active))
        assert ok==row.accepted
    print(f'Round{n}: {checked} comparisons, max difference {maximum:.3g}, G28 retained; PASS')


if __name__=='__main__':
    import sys
    for n in list(map(int,sys.argv[1:])) or [33,34,35]:audit(n)

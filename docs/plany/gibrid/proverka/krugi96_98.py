"""Independent ridge prediction on strictly mature date/target-date pairs."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('innovations',Path(__file__).with_name('krugi93_95.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
prev=old.prev;lead=old.lead;ROOT=old.ROOT;inputs=old.inputs;pool=old.pool
RULES={n:('OWN','ALL','DIF') for n in (96,97,98)}


def features(dates,history,h):
    bank={}
    for j in (1,5,22):
        x=history[j].sort_index();end=x.index.searchsorted(dates,side='left');total=np.r_[0.,x.to_numpy().cumsum()]
        pieces=[]
        for window in (1,5,22):
            value=np.zeros(len(dates));valid=end>=window
            value[valid]=(total[end[valid]]-total[end[valid]-window])/window;pieces.append(value)
        bank[j]=np.column_stack(pieces)
    cube=np.asarray([bank[j] for j in (1,5,22)])
    return {'OWN':bank[h],'ALL':np.column_stack([bank[j] for j in (1,5,22)]),'DIF':np.column_stack([bank[h],bank[1]-bank[22],cube.max(axis=0)-cube.min(axis=0)])}


def fit(dates,x,pairs,n):
    design=np.column_stack([np.ones(len(dates)),x]);location=pd.Index(dates).get_indexer(pairs.date)
    assert (location>=0).all()
    training=design[location];response=pairs.y.to_numpy()
    y=np.clip(response,.25,4)-1 if n==97 else np.clip(np.log(response),-np.log(4),np.log(4))
    mult=np.ones(len(dates));counts=np.zeros(len(dates),int)
    for i,date in enumerate(dates):
        available=pairs.tp.lt(date).to_numpy()
        if n==98 and available.any():
            last=np.sort(pairs.loc[available,'tp'].unique())[-63:];available &= pairs.tp.isin(last).to_numpy()
        X=training[available];Y=y[available];counts[i]=len(X)
        if not len(X):continue
        gram=np.einsum('ij,ik->jk',X,X)+22*np.eye(X.shape[1]);rhs=np.einsum('ij,i->j',X,Y)
        beta=np.linalg.solve(gram,rhs)
        # Independent first-order optimality check including the intercept penalty.
        residual=np.sum(X*beta,axis=1)-Y
        gradient=np.einsum('ij,i->j',X,residual)+22*beta
        assert np.max(abs(gradient))<1e-8
        z=float(np.dot(design[i],beta))
        mult[i]=np.clip(1+z,.5,2) if n==97 else np.exp(np.clip(z,-np.log(2),np.log(2)))
    return mult,counts


def forecasts(rows,h,n,events,prices):
    baseline=lead.status.forecast(rows,h,44,events,prices);p=rows.copy().reset_index(drop=True)
    p['baseline']=.25*p.f_harj+.75*p.B;p['baseline_reference']=baseline.H44_W75
    period=rows.period_tag.iloc[0];source=pool.source(period,h)
    pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],source[['ticker','date','tp','rv']],check_exact=True)
    p['P']=source.P.to_numpy();history={j:old.observations(pool.source(period,j)) for j in (1,5,22)}
    dates=pd.DatetimeIndex(sorted(p.date.unique()));bank=features(dates,history,h)
    pairframe=pd.DataFrame({'ticker':p.ticker,'date':p.date,'tp':p.tp,'ratio':p.rv/p.P})
    pairs=pairframe.groupby(['date','tp']).agg(y=('ratio','mean'),papers=('ticker','nunique')).reset_index()
    pairs=pairs.loc[pairs.papers.ge(12)].sort_values(['tp','date']).reset_index(drop=True)
    assert pairs.tp.gt(pairs.date).all();out={}
    for rule in RULES[n]:
        multiplier,count=fit(dates,bank[rule],pairs,n)
        value=p.copy();value['M']=p.date.map(pd.Series(multiplier,index=dates));value['count']=p.date.map(pd.Series(count,index=dates))
        value[f'H{n}_{rule}']=p.P*value.M;out[rule]=value
    return out


def audit(n):
    events,prices=inputs();root=ROOT/f'krug_{n}';data=Path('data/regen/gl3v_gibrid')/f'krug_{n}'
    rez=pd.read_csv(root/'REZ.csv').set_index(['h','period','pravilo'])
    dm=pd.read_csv(root/'ZNACH.csv').set_index(['h','period','pravilo'])
    err=pd.read_csv(root/'RMSE_MAE.csv').set_index(['h','period','pravilo'])
    cover=pd.read_csv(root/'COVERAGE.csv').set_index(['h','period','pravilo'])
    papers=pd.read_csv(root/'PO_BUMAGAM.csv').set_index(['h','period','pravilo','ticker'])
    annual=pd.read_csv(root/'PO_GODAM.csv').set_index(['h','period','pravilo','year'])
    pvalues={};checked=0;maximum=0.
    for h in (1,5,22):
        for period in ('full','T2019','extended'):
            raw=prev.source(period,h).assign(period_tag=period);p_all=forecasts(raw,h,n,events,prices)
            for rule in RULES[n]:
                p=p_all[rule];name=f'H{n}_{rule}';saved=pd.read_parquet(data/f'{name}_{period}_h{h}.parquet')
                for col in (name,'baseline','baseline_reference','P','M'):
                    np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14)
                    maximum=max(maximum,float(np.nanmax(abs(p[col]-saved[col]))));checked+=len(p)
                for col in ('count',):np.testing.assert_array_equal(p[col],saved[col])
                assert cover.loc[(h,period,name),'changed']==saved[name].ne(saved.baseline_reference).sum()
                for label,g in [(period,p)]+([('full_bez2022',p.loc[p.date.dt.year.ne(2022)])] if period=='full' else []):
                    key=(h,label,name)
                    np.testing.assert_allclose(prev.a.old.qlike(g,name),rez.loc[key,'m17'],rtol=1e-12,atol=1e-14)
                    np.testing.assert_allclose(prev.a.old.qlike(g,name)-prev.a.old.qlike(g,'baseline_reference'),rez.loc[key,'delta_vs_H44_W75'],rtol=1e-10,atol=1e-14)
                    pvalues[key]=prev.a.old.pvalue(g,name,h)
                    np.testing.assert_allclose(pvalues[key],dm.loc[key,'p2'],rtol=1e-10,atol=1e-14)
                    np.testing.assert_allclose([np.sqrt(np.mean((g[name]-g.rv)**2)),np.mean(abs(g[name]-g.rv))],err.loc[key,['rmse','mae']],rtol=1e-12,atol=1e-14)
                for ticker,g in p.groupby('ticker'):np.testing.assert_allclose(prev.a.old.qlike(g,name),papers.loc[(h,period,name,ticker),'qlike'],rtol=1e-12,atol=1e-14)
                for year,g in p.groupby(p.date.dt.year):np.testing.assert_allclose(prev.a.old.qlike(g,name),annual.loc[(h,period,name,year),'m17'],rtol=1e-12,atol=1e-14)
    for rule in RULES[n]:
        name=f'H{n}_{rule}'
        for periods,col in [(['full'],'p2_holm3'),(['extended'],'p2_holm3'),(['full','T2019','full_bez2022'],'p2_holm9')]:
            keys=[(h,p,name) for p in periods for h in (1,5,22)]
            np.testing.assert_allclose(prev.a.old.holm([pvalues[k] for k in keys]),[dm.loc[k,col] for k in keys],rtol=1e-10,atol=1e-14)
    lead.audit_registry(n)
    print(n,checked,'forecast/input/addition comparisons; maximum',maximum,'QLIKE/DM/Holm/metrics/coverage: PASS')


if __name__=='__main__':
    import sys
    for n in list(map(int,sys.argv[1:])) or [96,97,98]:audit(n)

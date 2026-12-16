"""Pure single-policy numbers; no file, model or historical-reader imports."""
import math
import numpy as np
import pandas as pd
from scipy import stats
H=(1,5,22)
BENCH=('harj','xgb','lgbm')
P=('p2','p1','p2_hln','p1_hln')

def holm(p):
    p=np.asarray(p,float)
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('p outside [0,1]')
    order=np.argsort(p,kind='stable');out=np.empty(len(p))
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return out

def dm(d,h):
    d=np.asarray(d,float);T=len(d)
    if T<=h or not np.isfinite(d).all():raise ValueError('DM length/finite')
    L=max(h-1,math.floor(4*(T/100)**(2/9)));z=d-d.mean()
    lrv=float(np.sum(z*z))/T
    for k in range(1,min(L,T-1)+1):lrv+=2*(1-k/(L+1))*float(np.sum(z[k:]*z[:-k]))/T
    out=dict(T=T,lag=L,mean_d=float(d.mean()),lrv=lrv)
    if lrv<=0:return out|{k:float('nan') if k.startswith('dm') else 1. for k in ('dm',*P,'dm_hln')}
    value=d.mean()/np.sqrt(lrv/T);arg=(T+1-2*h+h*(h-1)/T)/T
    if arg<=0:raise ValueError('HLN length')
    hln=value*np.sqrt(arg)
    return out|dict(dm=float(value),p2=float(2*stats.norm.sf(abs(value))),p1=float(stats.norm.sf(value)),
       dm_hln=float(hln),p2_hln=float(2*stats.t.sf(abs(hln),T-1)),p1_hln=float(stats.t.sf(hln,T-1)))

def validate(frame,period):
    cols=['date','ticker','tp','rv','forecast']+['loss_'+b for b in BENCH]
    if not set(cols)<=set(frame):raise ValueError('schema')
    q=frame[cols].copy()
    if q.duplicated(['date','ticker']).any() or q.ticker.isna().any():raise ValueError('duplicate/unknown key')
    for key in ('date','tp'):
        q[key]=pd.to_datetime(q[key],errors='raise')
        if q[key].isna().any():raise ValueError('unknown date')
    years=q.date.dt.year
    if not (years.between(2017,2025) if period=='full' else years.eq(2019)).all():raise ValueError('origin period')
    if not q.tp.gt(q.date).all() or q.tp.max()>pd.Timestamp('2026-02-03'):raise ValueError('maturity')
    names=set(q.ticker)
    q=q.loc[np.isfinite(q.rv)&q.rv.gt(0)].copy()
    if len(names)!=17 or set(q.ticker)!=names:raise ValueError('M17 names')
    if not (np.isfinite(q.forecast)&q.forecast.gt(0)).all():raise ValueError('invalid forecast')
    for b in BENCH:
        if not (np.isfinite(q['loss_'+b])&q['loss_'+b].ge(0)).all():raise ValueError('invalid benchmark loss')
    return q.sort_values(['date','ticker']),names

def evaluate(full,test,policy_id):
    if not isinstance(policy_id,str) or not policy_id.strip():raise ValueError('single explicit policy_id')
    if set(full)!=set(H) or set(test)!=set(H):raise ValueError('three horizons required')
    metrics=[];rows=[];daily={};names=None
    for label,panels in [('full',full),('T2019',test),('full_bez2022',full)]:
        for h in H:
            q,current=validate(panels[h],'full' if label!='T2019' else 'T2019')
            if names is not None and current!=names:raise ValueError('name mismatch')
            names=current
            if label=='full_bez2022':q=q.loc[q.date.dt.year.ne(2022)].copy()
            if set(q.ticker)!=names:raise ValueError('exclude2022 M17 names')
            r=q.rv/q.forecast;q['loss']=r-np.log(r)-1
            loss=float(q.groupby('ticker').loss.mean().mean())
            err=q.rv-q.forecast
            metrics.append(dict(policy=policy_id,period=label,h=h,n=len(q),qlike=loss,
              rmse=float(np.sqrt(np.mean(err**2))*1.e4),mae=float(np.mean(abs(err))*1.e4)))
            weight=1/(17*q.groupby('ticker').date.transform('size'))
            for b in BENCH:
                d=((q['loss_'+b]-q.loss)*weight).groupby(q.date).sum().sort_index()
                expected=float(q.groupby('ticker')['loss_'+b].mean().mean())-loss
                np.testing.assert_allclose(d.sum(),expected,atol=1.e-12,rtol=1.e-12)
                rows.append(dict(policy=policy_id,period=label,h=h,benchmark=b,**dm(d.to_numpy(),h)))
                daily[label,h,b]=d
    table=pd.DataFrame(rows)
    for p in P:
        for period,g in table.groupby('period'):
            assert len(g)==9
            table.loc[g.index,p+'_holm9_benchmarks_period']=holm(g[p])
            harj=g.loc[g.benchmark.eq('harj')];assert len(harj)==3
            table.loc[harj.index,p+'_holm3_harj_period']=holm(harj[p])
        harj=table.loc[table.benchmark.eq('harj')];assert len(harj)==9
        table.loc[harj.index,p+'_holm9_periods_harj']=holm(harj[p])
    return pd.DataFrame(metrics),table,daily

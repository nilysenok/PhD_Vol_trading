"""Independent development aggregations; no production metric helpers."""
import math
import numpy as np
import pandas as pd
from own44_core import TICKERS
WINDOWS={'full':('2015-01-05','2021-12-30'),'h1':('2015-01-05','2018-12-31'),'h2':('2019-01-01','2021-12-30')}


def from_frame(q):
    q=q.copy();q['date']=pd.to_datetime(q.date)
    if q.duplicated(['date','ticker']).any() or set(q.ticker)!=set(TICKERS):raise ValueError('saved shape')
    dates=np.sort(q.date.unique()).astype('datetime64[D]');shape=(len(dates),17)
    out={k:np.zeros(shape) for k in ('P','G','Gn','C','E')};out['M']=np.zeros(shape,bool)
    scales=[]
    for j,t in enumerate(TICKERS):
        z=q[q.ticker==t].sort_values('date');ix=np.searchsorted(dates,z.date.values.astype('datetime64[D]'))
        for key,col in [('P','pos'),('G','g_close'),('Gn','g_next'),('C','cost'),('E','entries')]:out[key][ix,j]=z[col].values
        out['M'][ix,j]=True
        if z.scale.nunique()!=1:raise ValueError('ticker scale varies')
        scales.append(float(z.scale.iloc[0]))
    if len(set(scales))!=1:raise ValueError('ticker scale disagreement')
    out.update(dates=dates,scale=scales[0]);return out


def metrics(result,rate,key='full',execution='close'):
    a,z=WINDOWS[key];dates=result['dates'];keep=(dates>=np.datetime64(a))&(dates<=np.datetime64(z))
    ds=pd.DatetimeIndex(dates[keep]);G=result['G' if execution=='close' else 'Gn'];C=result['C'];P=result['P'];E=result['E'];M=result['M']
    rr=rate.reindex(ds).ffill().bfill().values
    if not np.isfinite(rr).all():raise ValueError('report rate missing')
    delta=np.r_[1,np.diff(ds.values).astype('timedelta64[D]').astype(float)]
    net=np.sum(G[keep]-C[keep],axis=1)/17;expo=np.sum(abs(P[keep]),axis=1)/17
    total=net+np.maximum(0,1-expo)*rr/365*delta-np.maximum(0,expo-1)*(rr+.02)/365
    excess=total-rr/365*delta
    avg=math.fsum(total)/len(total);sd=math.sqrt(math.fsum((float(v)-avg)**2 for v in total)/(len(total)-1))
    sh=math.fsum(excess)/len(total)*math.sqrt(252)/sd if sd>1e-12 else 0.
    per=[];scale=result.get('scale',17/3)
    for j,t in enumerate(TICKERS):
        use=keep&M[:,j];n=int(use.sum())
        if n<30:raise ValueError('missing ticker history '+t)
        q=(G-C)[use,j];p=P[use,j];live=abs(p)>0
        cum=np.cumsum(q/scale);draw=-round(float(np.max(np.maximum.accumulate(cum)-cum))*100,2)
        win=round(float(np.mean(q[live]>0))*100,1) if live.any() else 0.
        per.append({'ticker':t,'sessions':n,'active_days':int(live.sum()),'wr':win,
                    'ret252':round(float(sum(q))*100/(n/252),2),'dd':draw,
                    'expo':round(float(np.mean(abs(p)))*100,1),'trades252':round(float(E[use,j][1:].sum())/(n/252),1)})
    active=[p['wr'] for p in per if p['active_days']];large=[p['wr'] for p in per if p['active_days']>=30]
    ret252=float(np.mean([p['ret252'] for p in per]));factor=float(np.mean([p['sessions'] for p in per]))/252/7
    return {'sharpe':round(sh,3),'sharpe_exact':sh,'orig17':float(np.mean([p['wr'] for p in per])),
            'active':float(np.mean(active)) if active else 0.,'without_lt30':float(np.mean(large)) if large else None,
            'calendar_income_legacy':float(f'{float(f"{ret252:.10g}")*factor:.10g}') if key=='full' else None,
            'ret252':ret252,'dd':float(np.mean([p['dd'] for p in per])),'expo':float(np.mean([p['expo'] for p in per])),
            'per_ticker':per,'rate_first':float(rr[0]),'rate_last':float(rr[-1]),'n_sessions':len(ds)}


def yearly(result,rate):
    out={};dates=result['dates']
    for year in range(2015,2022):
        keep=dates.astype('datetime64[Y]').astype(int)+1970==year
        q=(result['G']-result['C'])[keep]/17;ds=pd.DatetimeIndex(dates[keep])
        exposure=abs(result['P'][keep]).sum(axis=1)/17;rr=rate.reindex(ds).ffill().bfill().values
        delta=np.r_[1,np.diff(ds.values).astype('timedelta64[D]').astype(float)]
        total=q.sum(axis=1)+np.maximum(0,1-exposure)*rr/365*delta
        excess=total-rr/365*delta;sd=np.std(total,ddof=1)
        out[str(year)]={'sharpe':round(float(np.mean(excess)*np.sqrt(252)/sd),3) if sd>1e-12 else 0.,
                        'net_period_pct':float(q.sum()*100),'exposure_pct':float(np.mean(exposure)*100)}
    return out

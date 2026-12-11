"""Independent train metrics from own daily arrays; no production metric imports."""
import math
import numpy as np,pandas as pd
from own43_core import TICKERS
WINDOWS={'full':('2015-01-05','2021-12-30'),'h1':('2015-01-05','2018-12-31'),'h2':('2019-01-01','2021-12-30')}


def metrics(result,rate,key='full',execution='close'):
    a,z=WINDOWS[key];dates=result['dates'];keep=(dates>=np.datetime64(a))&(dates<=np.datetime64(z))
    ds=pd.DatetimeIndex(dates[keep]);G=result['G' if execution=='close' else 'Gn'];C=result['C'];P=result['P'];E=result['E'];M=result['M']
    rr=rate.reindex(ds).ffill().bfill().values;assert np.isfinite(rr).all()
    delta=np.r_[1,np.diff(ds.values).astype('timedelta64[D]').astype(float)]
    net=np.sum(G[keep]-C[keep],axis=1)/17;expo=np.sum(abs(P[keep]),axis=1)/17
    total=net+np.maximum(0,1-expo)*rr/365*delta-np.maximum(0,expo-1)*(rr+.02)/365
    excess=total-rr/365*delta
    avg=math.fsum(total)/len(total);sd=math.sqrt(math.fsum((float(v)-avg)**2 for v in total)/(len(total)-1))
    sh=math.fsum(excess)/len(total)*math.sqrt(252)/sd if sd>1e-12 else 0.
    per=[]
    for j,t in enumerate(TICKERS):
        use=keep&M[:,j];n=int(use.sum());assert n>=30
        q=(G-C)[use,j];p=P[use,j];live=abs(p)>0;scale=17/3
        cum=np.cumsum(q/scale);draw=-round(float(np.max(np.maximum.accumulate(cum)-cum))*100,2)
        win=round(float(np.mean(q[live]>0))*100,1) if live.any() else 0.
        per.append({'ticker':t,'sessions':n,'active_days':int(live.sum()),'wr':win,'ret252':round(float(sum(q))*100/(n/252),2),
                    'dd':draw,'expo':round(float(np.mean(abs(p)))*100,1),'trades252':round(float(E[use,j][1:].sum())/(n/252),1)})
    active=[p['wr'] for p in per if p['active_days']];large=[p['wr'] for p in per if p['active_days']>=30]
    ret252=float(np.mean([p['ret252'] for p in per]));factor=float(np.mean([p['sessions'] for p in per]))/252/7
    return {'sharpe':round(sh,3),'sharpe_exact':sh,'orig17':float(np.mean([p['wr'] for p in per])),
            'active':float(np.mean(active)) if active else 0.,'without_lt30':float(np.mean(large)) if large else None,
            'calendar_income_legacy':float(f'{ret252*factor:.10g}') if key=='full' else None,
            'ret252':ret252,'dd':float(np.mean([p['dd'] for p in per])),'expo':float(np.mean([p['expo'] for p in per])),
            'per_ticker':per,'rate_first':float(rr[0]),'rate_last':float(rr[-1]),'n_sessions':len(ds)}

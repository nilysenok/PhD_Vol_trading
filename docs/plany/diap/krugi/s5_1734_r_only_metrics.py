"""Independent frozen1734 daily metrics. No native financial imports."""

KEYS=('sharpe_ew','dohodnost_pct','ekspoziciya_pct','sdelok_vhodov_v_god',
    'prosadka_pct','dolya_pribylnyh_dnej_pct')
WINDOWS=dict(R=('2015-01-01','2021-12-31'),R1=('2015-01-01','2018-12-31'),R2=('2019-01-01','2021-12-31'))


def matrices(days,names,window):
    import numpy as np
    import pandas as pd
    a,z=map(pd.Timestamp,window)
    selected=days[(days.den>=a)&(days.den<=z)&days.ticker.isin(names)]
    if selected.duplicated(['ticker','den']).any():raise ValueError('Duplicate paper-day')
    calendar=pd.DatetimeIndex(sorted(selected.den.unique()))
    values={}
    for key in ('net','eksp','vhody'):
        wide=selected.pivot(index='den',columns='ticker',values=key).reindex(index=calendar,columns=names)
        values[key]=wide.fillna(0.).to_numpy(float)
    return calendar,values,((z-a).days+1)/365.25


def sharpe(excess,total,scale):
    import numpy as np
    if len(total)<2:return float('nan')
    std=float(np.std(total,ddof=1))
    return float(np.mean(excess)*scale/std) if std>1e-12 else 0.


def portfolio(days,rate,names,window):
    import numpy as np
    import pandas as pd
    calendar,values,_=matrices(days,names,window)
    kr=rate.reindex(calendar).to_numpy(float)
    if np.isnan(kr).any():raise ValueError('Rate does not cover selected calendar')
    delta=np.ones(len(calendar));delta[1:]=np.diff(calendar.to_numpy()).astype('timedelta64[D]').astype(float)
    r=values['net'].sum(axis=1)/len(names)
    exposure=np.minimum(1.,values['eksp'].sum(axis=1)/len(names))
    funding=kr*delta/365.
    total=r+(1-exposure)*funding
    return pd.DataFrame(dict(r=r,e=exposure,kr=kr,cal=delta,total=total,excess=total-funding),index=calendar)


def metrics(days,rate,names,window):
    import numpy as np
    calendar,v,years=matrices(days,names,window);n=len(calendar)
    series=portfolio(days,rate,names,window);net=v['net'];active=v['eksp']>0
    path=np.cumsum(net,axis=0)
    dd=(np.maximum.accumulate(path,axis=0)-path).max(axis=0) if n else np.full(len(names),np.nan)
    count=active.sum(axis=0);winners=((net>0)&active).sum(axis=0)
    out=dict(dohodnost_pct=float((net.sum(axis=0)/years*100).mean()),prosadka_pct=float((-dd*100).mean()),
        ekspoziciya_pct=float((v['eksp'].sum(axis=0)/(n if n else np.nan)*100).mean()),
        sdelok_vhodov_v_god=float((v['vhody'].sum(axis=0)/years).mean()),
        dolya_pribylnyh_dnej_pct=float((np.where(count>0,winners/np.maximum(count,1),0)*100).mean()))
    ex=series.excess.to_numpy();total=series.total.to_numpy();center=ex-ex.mean() if n else ex
    second=float(np.mean(center**2)) if n else float('nan')
    skew=float(np.mean(center**3)/second**1.5) if n>=3 and second>0 else float('nan')
    kurt=float(np.mean(center**4)/second**2) if n>=3 and second>0 else float('nan')
    out.update(sharpe_ew=sharpe(ex,total,np.sqrt(n/years)),sharpe_ew_252=sharpe(ex,total,np.sqrt(252)),
        sharpe_den=sharpe(ex,total,1.),skos=skew,kurtosis=kurt,n_dnej=n,let=years,
        vhodov=int(v['vhody'].sum()),dnej_v_pozicii=int(active.sum()),bumag_s_vhodami=int((v['vhody'].sum(axis=0)>0).sum()))
    return {k:out[k] for k in KEYS+tuple(k for k in out if k not in KEYS)}


def year_metrics(series,year):
    import pandas as pd
    import numpy as np
    a,z=pd.Timestamp(year,1,1),pd.Timestamp(year,12,31)
    s=series.loc[(series.index>=a)&(series.index<=z)];n=len(s)
    if not n:return dict(n_dnej=0,sharpe_ew=float('nan'),dohodnost_pct=float('nan'))
    return dict(n_dnej=n,sharpe_ew=sharpe(s.excess.to_numpy(),s.total.to_numpy(),np.sqrt(n/(((z-a).days+1)/365.25))),
        dohodnost_pct=float(s.r.sum())*100.)


def deviations(metrics,goals):
    import math
    keys=('sharpe_ew','dohodnost_pct','prosadka_pct','dolya_pribylnyh_dnej_pct')
    result={}
    for k in keys:
        v,c=float(metrics[k]),float(goals[k])
        if math.isnan(v):result[k]=float('nan')
        elif k=='prosadka_pct':result[k]=max(0.,(abs(v)-abs(c))/abs(c))
        else:result[k]=max(0.,(c-v)/abs(c))
    return result


def summarize(market,result,goals):
    import s5_1734_r_only_money as M
    out={k:metrics(result['dni'],market['stavka'],market['bumagi'],window) for k,window in WINDOWS.items()}
    excess=deviations(out['R'],goals)
    out['R_deviations']=excess
    out['R_mera']=float('nan') if any(v!=v for v in excess.values()) else max(excess.values())
    full=portfolio(result['dni'],market['stavka'],market['bumagi'],WINDOWS['R'])
    out['years']={str(y):year_metrics(full,y) for y in range(2015,2022)}
    reduced,count=M.without_best(result['dni'],result['sdelki'],WINDOWS['R'])
    out['without_best5']=metrics(reduced,market['stavka'],market['bumagi'],WINDOWS['R']);out['removed_best5']=count
    out['right_mark']={t:dict(timestamp=str(market['bary'][t].vremya.iloc[-1]),close=float(market['bary'][t].close.iloc[-1]),
        position=float(p[-1])) for t,p in result['positions'].items()}
    return out

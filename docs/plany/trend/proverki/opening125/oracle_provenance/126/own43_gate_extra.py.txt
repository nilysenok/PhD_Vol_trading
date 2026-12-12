"""Independent fixed S3h and original17 gate aggregates, reused own P122.
No data I/O or production strategy/metric imports.
"""
import numpy as np
import pandas as pd
from own43_core import TICKERS,keys_of,reconstruct,positions
START=pd.Timestamp('2022-01-03');END=pd.Timestamp('2026-02-03');YEARS=4+34/365
TARGET={'S3':(.62,16.4,-34.9,51.6),'S4':(.92,14.8,-28.,52.2)}

def simulate(mk,strat):
    if strat=='S3':return calculate_s3(mk)
    if strat=='S4':return reconstruct(mk,'H4',positions(mk,20,.50))
    raise ValueError('only fixed S3h/B20q50')

def calculate_s3(mk):
    """Own fixed S3h: channel50/50 H1, xd, hh126+a63, 3 fixed slots."""
    states={};keys={}
    for t in TICKERS:
        b=mk.bars['H1'][t]
        hi=pd.Series(b.h).rolling(50).max().shift().values
        lo=pd.Series(b.l).rolling(50).min().shift().values
        raw=np.zeros(len(b.c),bool);on=False
        for i in range(len(b.c)):
            on=not(b.c[i]<lo[i]) if on else b.c[i]>hi[i]
            raw[i]=on
        last=np.r_[b.day[1:]!=b.day[:-1],True];out=np.zeros(len(raw),bool);held=False
        for i in range(len(raw)):
            held=bool(raw[i]) if last[i] else bool(held or raw[i])
            out[i]=held
        states[t]=out;keys[t]=keys_of(b)
    grid=np.unique(np.concatenate(list(keys.values())))
    months=(grid//64).astype('datetime64[D]').astype('datetime64[M]')
    first={}
    for d in mk.cal['D']:first.setdefault(d.astype('datetime64[M]'),d)
    rdays=mk.rate.index.values.astype('datetime64[D]')
    accum=np.cumsum(np.log1p(mk.rate.values/365));selection={}
    for month,f in first.items():
        score=np.full(17,-np.inf);passes=np.zeros(17,bool)
        for j,t in enumerate(TICKERS):
            b=mk.bars['D'][t];i=np.searchsorted(b.days,f)-1
            if i>=125:score[j]=b.c[i]/max(b.c[i-125:i+1])
            if i>=63:
                a,z=np.searchsorted(rdays,[b.days[i-63],b.days[i]])
                passes[j]=b.c[i]/b.c[i-63]-1>np.expm1(accum[z]-accum[a])
        order=np.argsort(-score,kind='stable')
        selection[month]=(order[np.isfinite(score[order])][:3],passes)
    pos=np.zeros((len(grid),17))
    lookup={t:np.searchsorted(keys[t],grid,side='right')-1 for t in TICKERS}
    for i,month in enumerate(months):
        order,ok=selection[month]
        for j in order:
            k=lookup[TICKERS[j]][i]
            if k>=0 and ok[j] and states[TICKERS[j]][k]:pos[i,j]=17/3
    return reconstruct(mk,'H1',pos)

def as_frame(result,scale):
    rows=[]
    for j,t in enumerate(TICKERS):
        for i in np.flatnonzero(result['M'][:,j]):
            rows.append({'date':pd.Timestamp(result['dates'][i]),'ticker':t,
                         'pos':result['P'][i,j],'g_close':result['G'][i,j],
                         'g_next':result['Gn'][i,j],'cost':result['C'][i,j],
                         'entries':result['E'][i,j],'scale':scale})
    return pd.DataFrame(rows)

def shortfalls(strat, sh, ret, dd, wr):
    a,b,c,d=TARGET[strat]
    return {'sharpe':max(0.,(a-sh)/a),'return':max(0.,(b-ret)/b),
            'drawdown':max(0.,(abs(dd)-abs(c))/abs(c)), 'win_share':max(0.,(d-wr)/d)}


def evaluate(q, rate, strat):
    assert q.date.min()>=START and q.date.max()<=END
    dates=pd.DatetimeIndex(sorted(q.date.unique()))
    by=q.groupby('ticker',sort=True); tickers=sorted(q.ticker.unique())
    assert len(tickers)==17
    per=[]; net_wide=pd.DataFrame(0.,index=dates,columns=tickers)
    expo_wide=net_wide.copy()
    for t,g in by:
        g=g.sort_values('date'); p=g.pos.values; net=(g.g_close-g.cost).values
        live=abs(p)>0; n=len(g); scale=float(g.scale.iloc[0]) if 'scale' in g else 1.
        cum=np.cumsum(net/scale)
        dd=round(float(np.max(np.maximum.accumulate(cum)-cum))*100,2)
        wr=100*float(np.mean(net[live]>0)) if live.any() else 0.
        net_wide.loc[g.date,t]=net; expo_wide.loc[g.date,t]=abs(p)
        per.append({'ticker':t,'sessions':n,'active_days':int(live.sum()),'profit_days':int(((net>0)&live).sum()),
                    'win_share_exact':wr,'win_share_rounded':round(wr,1),
                    'return_calendar_rounded':round(float(sum(net))*100/YEARS,2),
                    'return_252_rounded':round(float(sum(net))*100/(n/252),2),
                    'return_period':float(sum(net))*100,'drawdown_rounded':-dd,
                    'exposure_rounded':round(float(np.mean(abs(p)))*100,1),
                    'trades_calendar_rounded':round(float(g.entries.values[1:].sum())/YEARS,1),
                    'scale':scale})
    active=[p for p in per if p['active_days']>0]
    mean=lambda key,rows=per:float(np.mean([p[key] for p in rows])) if rows else 0.
    nr=net_wide.sum(axis=1).values/17; exposure=expo_wide.sum(axis=1).values/17
    cd=np.r_[1.,np.diff(dates.values).astype('timedelta64[D]').astype(float)]
    # Exact old convention: reindex on session dates THEN forward/backward fill.
    kra=rate.reindex(dates).ffill().bfill().values; rf=kra/365
    total=nr+np.maximum(0.,1-exposure)*rf*cd-np.maximum(0.,exposure-1)*(kra+.02)/365
    excess=total-rf*cd
    sd=float(np.std(total,ddof=1))
    sh_exact=float(excess.mean()*np.sqrt(252)/sd) if sd>1e-12 else 0.
    sh=round(sh_exact,3)
    out={'per_ticker':per,'n_tickers':len(per),'n_active_tickers':len(active),
         'inactive_tickers':[p['ticker'] for p in per if not p['active_days']],
         'n_sessions':len(dates),'years':YEARS,'sharpe_exact':sh_exact,'sharpe':sh,
         'sharpe_calendar':round(sh*np.sqrt(len(dates)/YEARS/252),3),
         'return_calendar':mean('return_calendar_rounded'),'return_252':mean('return_252_rounded'),
         'return_period':mean('return_period'),'drawdown_mean17':mean('drawdown_rounded'),
         'exposure_mean17':mean('exposure_rounded'),'trades_calendar':mean('trades_calendar_rounded'),
         'win_mean17':mean('win_share_rounded'),'win_mean_active':mean('win_share_rounded',active),
         'win_mean17_exact':mean('win_share_exact'),'win_mean_active_exact':mean('win_share_exact',active),
         'rate_source_first':str(rate.index.min().date()),'rate_source_last':str(rate.index.max().date()),
         'rate_at_first':float(kra[0]),'rate_at_last':float(kra[-1]),
         'rate_sessions_missing_before_fill':int(rate.reindex(dates).isna().sum())}
    denominator=sum(p['active_days'] for p in per)
    out['win_pooled']=100*sum(p['profit_days'] for p in per)/denominator if denominator else 0.
    for label, wr in [('mean17',out['win_mean17']),('active',out['win_mean_active'])]:
        lags=shortfalls(strat,sh,out['return_calendar'],out['drawdown_mean17'],wr)
        out['shortfalls_'+label]=lags;out['measure_'+label]=max(lags.values())
    return out


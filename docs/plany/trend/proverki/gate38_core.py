"""Independent122 core: textual extraction of independent P38/P121 and own S3h.
No production strategy or metric helper imports. Import reads no market.
"""
import numpy as np
import pandas as pd
TICKERS=['AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR']
START=pd.Timestamp('2022-01-03'); END=pd.Timestamp('2026-02-03')
YEARS=4+34/365
TARGET={'S3':(.62,16.4,-34.9,51.6),'S4':(.92,14.8,-28.,52.2)}

def calculate_s4(mk, window=504, level=.50):
    # Independent strategy, no production signal/selection/execution functions.
    states={}; mults={}; keys={}; ret={}
    idays,ic=mk.ref['idx']; sma=pd.Series(ic).rolling(100).mean().values
    good=ic>sma
    for t in TICKERS:
        b=mk.bars['H4'][t]; h=mk.bars['H1'][t]; db=mk.bars['D'][t]
        tr=np.r_[b.h[0]-b.l[0],np.maximum(b.h[1:]-b.l[1:],np.maximum(abs(b.h[1:]-b.c[:-1]),abs(b.l[1:]-b.c[:-1])))]
        atr=pd.Series(tr).rolling(40).mean().values
        up=np.zeros(len(b.c),bool); upper=(b.h[40]+b.l[40])/2+3*atr[40]; lower=(b.h[40]+b.l[40])/2-3*atr[40]
        on=b.c[40]>upper; up[40]=on
        for i in range(41,len(b.c)):
            u=(b.h[i]+b.l[i])/2+3*atr[i]; l=(b.h[i]+b.l[i])/2-3*atr[i]
            if u<upper or b.c[i-1]>upper:upper=u
            if l>lower or b.c[i-1]<lower:lower=l
            on=not(b.c[i]<lower) if on else b.c[i]>upper
            up[i]=on
        hi=pd.Series(h.h).rolling(50).max().shift().values; lo=pd.Series(h.l).rolling(50).min().shift().values
        hs=np.zeros(len(h.c),bool); on=False
        for i in range(len(h.c)):
            on=not(h.c[i]<lo[i]) if on else h.c[i]>hi[i]; hs[i]=on
        in_day=np.arange(len(h.c))-np.searchsorted(h.day,h.day)
        ends=np.r_[np.flatnonzero(in_day%4==0)[1:]-1,len(h.c)-1]
        ch=hs[ends]
        ii=np.searchsorted(idays,b.day)-1; flag=np.where(ii>=0,good[np.maximum(ii,0)],False)
        # Hard mf is absent on this soft-entry base (mf=()).
        comb=np.zeros(len(b.c),bool); mul=np.ones(len(b.c)); on=False; weight=1.
        for i in range(len(b.c)):
            new=bool(up[i] or ch[i]) if on else bool(up[i] and ch[i])
            if new and not on:weight=1. if flag[i] else .5
            on=new; comb[i]=on; mul[i]=weight
        states[t]=comb; mults[t]=mul
        keys[t]=b.day.astype(int)*64+np.arange(len(b.c))-np.searchsorted(b.day,b.day)
        ret[t]=np.r_[np.nan,(db.c[1:]+(0. if db.div is None else db.div[1:]))/db.c[:-1]-1]
    grid=np.unique(np.concatenate(list(keys.values()))); gd=(grid//64).astype('datetime64[D]')
    months=gd.astype('datetime64[M]'); first={}
    for d in mk.cal['D']:first.setdefault(d.astype('datetime64[M]'),d)
    selection={}
    rdays=mk.rate.index.values.astype('datetime64[D]'); accum=np.cumsum(np.log1p(mk.rate.values/365))
    for month,f in first.items():
        near=np.full(17,np.nan); momentum=np.full(17,np.nan); passes=np.zeros(17,bool)
        for j,t in enumerate(TICKERS):
            db=mk.bars['D'][t]; i=np.searchsorted(db.days,f)-1
            if i>=125:near[j]=db.c[i]/max(db.c[i-125:i+1])
            if i>=63:
                momentum[j]=np.log(db.c[i]/db.c[i-63])
                a,z=np.searchsorted(rdays,[db.days[i-63],db.days[i]])
                threshold=np.expm1(accum[z]-accum[a])
                passes[j]=db.c[i]/db.c[i-63]-1>threshold
            wins=[]; b=mk.bars['H4'][t]
            for k in range(max(1,i-window+1),i+1):
                bars=np.flatnonzero(b.day==db.days[k])
                if len(bars) and states[t][bars[0]]:wins.append(ret[t][k]>0)
            passes[j] &= len(wins)>=20 and np.mean(wins)>=level
        valid=np.isfinite(near)&np.isfinite(momentum); score=np.full(17,-np.inf)
        ids=np.flatnonzero(valid)
        for j in ids:
            score[j]=sum((sum(x[ids]<x[j])+(sum(x[ids]==x[j])-1)/2)/(len(ids)-1) if len(ids)>1 else 1. for x in (near,momentum))/2
        selection[month]=(np.argsort(-score,kind='stable')[np.isfinite(score[np.argsort(-score,kind='stable')])][:3],passes)
    pos=np.zeros((len(grid),17)); idx={t:np.searchsorted(keys[t],grid,side='right')-1 for t in TICKERS}
    for i,month in enumerate(months):
        order,ok=selection[month]; held=[]
        for j in order:
            t=TICKERS[j]; k=idx[t][i]
            if k>=0 and ok[j] and states[t][k]:held.append(j)
        for j in held:pos[i,j]=min(17/len(held),8.5)*mults[TICKERS[j]][idx[TICKERS[j]][i]]
    dates=mk.cal['H4']; P=np.zeros((len(dates),17)); G=P.copy(); C=P.copy()
    for j,t in enumerate(TICKERS):
        b=mk.bars['H4'][t]; s=pos[np.searchsorted(grid,keys[t]),j]; p=np.r_[0,s[:-1]]
        gross=p*np.r_[0,np.log(b.c[1:]/b.c[:-1])]+(0. if b.div is None else p*np.log1p(b.div/b.c))
        cost=.0005*abs(p-np.r_[0,p[:-1]])
        for k,d in enumerate(b.days):
            mask=b.day==d; ii=np.searchsorted(dates,d)
            P[ii,j]=np.mean(p[mask]);G[ii,j]=sum(gross[mask]);C[ii,j]=sum(cost[mask])
    return dates,P,G,C,pos



def keys_of(b):
    return b.day.astype(int)*64+np.arange(len(b.c))-np.searchsorted(b.day,b.day)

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

def reconstruct(mk,tf,pos):
    """Independent close/next/E/M from state weights on the union grid."""
    keys={t:keys_of(mk.bars[tf][t]) for t in TICKERS}
    grid=np.unique(np.concatenate(list(keys.values())));dates=mk.cal[tf]
    P=np.zeros((len(dates),17));G=P.copy();Gn=P.copy();C=P.copy();E=P.copy()
    M=np.zeros(P.shape,bool)
    if pos.shape!=(len(grid),17):raise ValueError('state grid shape mismatch')
    if not np.isfinite(pos).all() or (pos<0).any():raise ValueError('invalid long weights')
    leverage=float(np.max(np.sum(abs(pos),axis=1))/17)
    if leverage>1+1e-9:raise ValueError('leverage')
    for j,t in enumerate(TICKERS):
        b=mk.bars[tf][t];s=pos[np.searchsorted(grid,keys[t]),j]
        p=np.r_[0,s[:-1]];pp=np.r_[0,0,s[:-2]]
        c=b.c if b.rc is None else b.rc;o=b.o if b.ro is None else b.ro
        lr=np.r_[0,np.log(c[1:]/c[:-1])];gap=np.r_[0,np.log(o[1:]/c[:-1])]
        gross=p*lr;gn=pp*gap+p*np.log(c/o)
        if b.div is not None:
            gross+=p*np.log1p(b.div/c);gn+=pp*np.log1p(b.div/o)
        cost=.0005*abs(p-np.r_[0,p[:-1]])
        ent=np.r_[0,((p[1:]>0)&(p[:-1]==0))*p[1:]]
        for k,d in enumerate(b.days):
            mask=b.day==d;ix=np.searchsorted(dates,d)
            P[ix,j]=np.mean(p[mask]);G[ix,j]=sum(gross[mask])
            Gn[ix,j]=sum(gn[mask]);C[ix,j]=sum(cost[mask]);E[ix,j]=sum(ent[mask]);M[ix,j]=True
    return {'dates':dates,'P':P,'G':G,'Gn':Gn,'C':C,'E':E,'M':M,
            'weights':pos/17,'grid':grid,'leverage_max':leverage}

def simulate(mk,strat):
    if strat=='S3':return calculate_s3(mk)
    if strat!='S4':raise ValueError('only S3h/S4 G8C02')
    result=calculate_s4(mk,504,.50)
    out=reconstruct(mk,'H4',result[4])
    if not np.array_equal(out['dates'],result[0]):raise ValueError('calendar mismatch')
    for key,k in [('P',1),('G',2),('C',3)]:
        if np.max(abs(out[key]-result[k]))>1e-12:raise ValueError('independent reconstruction mismatch '+key)
    return out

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

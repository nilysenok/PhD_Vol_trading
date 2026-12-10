import sys, copy, json
from pathlib import Path
sys.path.insert(0,'scripts/trend')
import numpy as np, pandas as pd
import cel_cmd7 as C7, cel_run9 as R9, cel_dannye as D, cel_run as R
NAME='S4-H4-p40-m3-L-f0+mf100e50+hDN50+ch126a63wpa252top3wS50+dv'

def calculate(mk):
    # Independent strategy, no production signal/selection/execution functions.
    states={}; mults={}; keys={}; ret={}
    idays,ic=mk.ref['idx']; sma=pd.Series(ic).rolling(100).mean().values
    good=ic>sma
    for t in D.TICKERS:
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
        for j,t in enumerate(D.TICKERS):
            db=mk.bars['D'][t]; i=np.searchsorted(db.days,f)-1
            if i>=125:near[j]=db.c[i]/max(db.c[i-125:i+1])
            if i>=63:
                momentum[j]=np.log(db.c[i]/db.c[i-63])
                a,z=np.searchsorted(rdays,[db.days[i-63],db.days[i]])
                threshold=np.expm1(accum[z]-accum[a])
                passes[j]=db.c[i]/db.c[i-63]-1>threshold
            wins=[]; b=mk.bars['H4'][t]
            for k in range(max(1,i-251),i+1):
                bars=np.flatnonzero(b.day==db.days[k])
                if len(bars) and states[t][bars[0]]:wins.append(ret[t][k]>0)
            passes[j] &= len(wins)>=20 and np.mean(wins)>=.5
        valid=np.isfinite(near)&np.isfinite(momentum); score=np.full(17,-np.inf)
        ids=np.flatnonzero(valid)
        for j in ids:
            score[j]=sum((sum(x[ids]<x[j])+(sum(x[ids]==x[j])-1)/2)/(len(ids)-1) if len(ids)>1 else 1. for x in (near,momentum))/2
        selection[month]=(np.argsort(-score,kind='stable')[np.isfinite(score[np.argsort(-score,kind='stable')])][:3],passes)
    pos=np.zeros((len(grid),17)); idx={t:np.searchsorted(keys[t],grid,side='right')-1 for t in D.TICKERS}
    for i,month in enumerate(months):
        order,ok=selection[month]; held=[]
        for j in order:
            t=D.TICKERS[j]; k=idx[t][i]
            if k>=0 and ok[j] and states[t][k]:held.append(j)
        for j in held:pos[i,j]=min(17/len(held),8.5)*mults[D.TICKERS[j]][idx[D.TICKERS[j]][i]]
    dates=mk.cal['H4']; P=np.zeros((len(dates),17)); G=P.copy(); C=P.copy()
    for j,t in enumerate(D.TICKERS):
        b=mk.bars['H4'][t]; s=pos[np.searchsorted(grid,keys[t]),j]; p=np.r_[0,s[:-1]]
        gross=p*np.r_[0,np.log(b.c[1:]/b.c[:-1])]+(0. if b.div is None else p*np.log1p(b.div/b.c))
        cost=.0005*abs(p-np.r_[0,p[:-1]])
        for k,d in enumerate(b.days):
            mask=b.day==d; ii=np.searchsorted(dates,d)
            P[ii,j]=np.mean(p[mask]);G[ii,j]=sum(gross[mask]);C[ii,j]=sum(cost[mask])
    return dates,P,G,C,pos

if __name__=='__main__':
    mk,_=C7.market7(); mk=R9.Bundle(mk).market('dv'); result=calculate(mk)
    saved=R.load_series(R.CEL/NAME/'daily.parquet')[0]; ix=np.searchsorted(result[0],saved.dates)
    evidence={'candidate':NAME,'max_diff':{key:float(np.max(abs(result[k][ix]-getattr(saved,key)))) for k,key in enumerate(('P','G','C'),1)},'future_perturb':{}}
    print('MAX_DIFF', evidence['max_diff'],flush=True)
    for date in ['2018-06-01','2020-06-01']:
        bad=copy.deepcopy(mk); cutoff=np.datetime64(date)
        for tf in bad.bars.values():
            for b in tf.values():
                for field in ['c','o','h','l']:
                    a=getattr(b,field);a[b.day>cutoff]*=1.5
                if b.div is not None:b.div[b.day>cutoff]*=2
        dd,cc=bad.ref['idx'];cc[dd>cutoff]*=1.5
        got=calculate(bad); use=result[0]<=cutoff
        delta=max(float(np.max(abs(result[k][use]-got[k][use]))) for k in (1,2,3))
        print('FUTURE_PERTURB',date,delta,flush=True)
        import cel_grid37 as GG, cel_run13 as RR
        production=RR.wides_on(bad,GG.all_by_name37()[NAME],{})[0]
        prod_delta=max(float(np.max(abs(result[k][use]-getattr(production,key)[use]))) for k,key in enumerate(('P','G','C'),1))
        print('PRODUCTION_FUTURE_PERTURB',date,prod_delta,flush=True)
        evidence['future_perturb'][date]={'independent':delta,'production':prod_delta}
    evidence['leverage_max']=float(np.max(np.sum(abs(result[4]),axis=1))/17)
    shares=[]; counts=[]
    for j in range(17):
        live=abs(saved.P[:,j])>0; counts.append(int(live.sum()))
        if live.sum()>=30:shares.append(100*np.mean((saved.G-saved.C)[live,j]>0))
    evidence['share_no_lt30']=float(np.mean(shares)); evidence['ticker_day_counts']=counts
    print(json.dumps(evidence,ensure_ascii=False),flush=True)
    assert max(evidence['max_diff'].values())<1e-12
    assert all(max(v.values())<1e-12 for v in evidence['future_perturb'].values())
    assert evidence['leverage_max']<=1.000000001
    if len(sys.argv)>1:Path(sys.argv[1]).write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n')

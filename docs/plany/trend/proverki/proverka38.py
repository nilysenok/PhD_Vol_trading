import sys, copy, json
from pathlib import Path
sys.path.insert(0,'scripts/trend')
import numpy as np, pandas as pd
import cel_cmd7 as C7, cel_run9 as R9, cel_dannye as D, cel_run as R
NAME='S4-H4-p40-m3-L-f0+mf100e50+hDN50+ch126a63wpa504p45top3wS50+dv'

def calculate(mk, window=504, level=.45):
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
            for k in range(max(1,i-window+1),i+1):
                bars=np.flatnonzero(b.day==db.days[k])
                if len(bars) and states[t][bars[0]]:wins.append(ret[t][k]>0)
            passes[j] &= len(wins)>=20 and np.mean(wins)>=level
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


TMP=Path('/tmp/trend38_run/docs/plany/trend/cel')
RESTORED=Path('/tmp/trend38_restored_development')
START=np.datetime64('2015-01-05'); LAST=np.datetime64('2021-12-30')
CONTROL=NAME.replace('wpa504p45','wpa252')
BASIS=NAME.replace('wpa504p45','')
S4W=BASIS.replace('hDN50','uDN50')

def read_dev(name):
    paths=[RESTORED/name/'daily.parquet',TMP/name/'daily.parquet', R.CEL/name/'daily.parquet',
           R.CEL/'otkr_razrabotka'/name/'daily.parquet']
    p=next(p for p in paths if p.exists())
    q=pd.read_parquet(p,filters=[('date','>=',pd.Timestamp(START)),
                                  ('date','<',pd.Timestamp(LAST+1))])
    assert np.datetime64(q.date.max(),'D')<=LAST
    return q

def daily(q):
    net=q.assign(net=q.g_close-q.cost).pivot(index='date',columns='ticker',values='net').fillna(0).sum(axis=1)/17
    pos=q.assign(live=abs(q.pos)>0).pivot(index='date',columns='ticker',values='live').eq(True).any(axis=1)
    return pd.DataFrame({'net':net,'live':pos})

def overlap(a,b):
    a,b=daily(a).align(daily(b),join='inner')
    return {'common_days':float((a.live&b.live).sum()/(a.live|b.live).sum()),
            'correlation':float(np.corrcoef(a.net,b.net)[0,1]) if min(a.net.std(),b.net.std())>0 else -1.}

def metrics(result,rate,start=START,end=LAST):
    dates,P,G,C,_=result; use=(dates>=start)&(dates<=end)
    allshares=[]; active=[]; counts=[]
    for j in range(17):
        live=use&(abs(P[:,j])>0); counts.append(int(live.sum()))
        sh=round(float(((G-C)[live,j]>0).mean())*100,1) if live.any() else 0.
        allshares.append(sh)
        if live.any(): active.append(sh)
    ds=pd.DatetimeIndex(dates[use]); net=(G[use]-C[use]).sum(axis=1)/17
    exp=abs(P[use]).sum(axis=1)/17
    rr=rate.reindex(ds).ffill().bfill().values; cd=np.r_[1,np.diff(dates[use]).astype('timedelta64[D]').astype(float)]
    total=net+np.maximum(0,1-exp)*rr/365*cd
    sh=float((total-rr/365*cd).mean()*np.sqrt(252)/np.std(total,ddof=1))
    return {'sharpe':round(sh,3),'sharpe_exact':sh,'wr_mean17':float(np.mean(allshares)),
            'wr_active':float(np.mean(active)),'counts':counts,
            'wr_no_lt30':float(np.mean([v for v,n in zip(allshares,counts) if n>=30])),
            'inactive':[D.TICKERS[j] for j,n in enumerate(counts) if n==0],
            'lt30':[D.TICKERS[j] for j,n in enumerate(counts) if n<30]}

def selection():
    df=pd.read_csv(TMP/'reestr.csv'); by=df.set_index('name')
    bs=float(by.loc[S4W,'wr_t']); bx=float(by.loc[BASIS,'wr_t'])
    choices={}; details={}
    for w in (126,252,504):
        names=[CONTROL if (w,p)==(252,50) else CONTROL.replace('wpa252',f'wpa{w}p{p}') for p in (45,50,55,60)]
        ok=[]; points=[]
        for i,n in enumerate(names):
            r=by.loc[n]; hood=[names[j] for j in range(4) if abs(j-i)==1]
            kk=float(np.mean([by.loc[x,'mera_k'] for x in [n]+hood]))
            passed=bool(r.sharpe>=.92 and r.sharpe_h1>=.92 and r.sharpe_h2>=.92 and r.ret_k>=14.8
                        and r.wr_t>=bs+.1-1e-9 and r.wr_t>=bx-1e-9 and r.sharpe_next>=.5*r.sharpe)
            points.append({'name':n,'passed':passed,'K38':kk,'wr_t':float(r.wr_t),'sharpe':float(r.sharpe),
                           'sh1':float(r.sharpe_h1),'sh2':float(r.sharpe_h2),'ret_k':float(r.ret_k)})
            if passed:ok.append((n,kk,float(r.sharpe),int(r.num)))
        ordered=[]
        while ok:
            low=min(x[1] for x in ok)
            tied=[x for x in ok if x[1]-low<.005 or x[1]==low]
            best=min(tied,key=lambda x:(-x[2],x[3])); ordered.append(best[0]);ok.remove(best)
        choices[str(w)]=ordered
        details[str(w)]=points
    return choices,details

def saved_aggregates(q):
    per=[]
    for _,g in q.groupby('ticker'):
        net=(g.g_close-g.cost).values;scale=float(g.scale.iloc[0]);cum=np.cumsum(net/scale)
        per.append({'n':len(g),'ret252':round(net.sum()*100/(len(g)/252),2),
                    'ret7':round(net.sum()*100/7,2),
                    'dd':-round(float(np.max(np.maximum.accumulate(cum)-cum))*100,2)})
    factor=np.mean([r['n'] for r in per])/252/7
    return {'calendar_registry_independent':float(f"{np.mean([r['ret252'] for r in per])*factor:.10g}"),
            'calendar_exact7_mean_rounded':float(np.mean([r['ret7'] for r in per])),
            'dd_mean17':float(np.mean([r['dd'] for r in per]))}

def audit_opened_development(whitelist, output):
    import csv
    with open(whitelist) as f:
        rows=list(csv.DictReader(f))
    assert set(rows[0])=={'num','s4'}
    result={}
    for candidate in (NAME,NAME.replace('wpa504p45','wpa504p50')):
        q=read_dev(candidate); comparisons=[];missing=[]; seen=set()
        for r in rows:
            name=r['s4']
            if name in seen:continue
            seen.add(name)
            paths=[RESTORED/name/'daily.parquet',TMP/name/'daily.parquet',R.CEL/name/'daily.parquet',R.CEL/'otkr_razrabotka'/name/'daily.parquet']
            if not any(p.exists() for p in paths):
                missing.append({'opening':r['num'],'name':name});continue
            comparisons.append({'opening':r['num'],'name':name,**overlap(q,read_dev(name))})
        result[candidate]={'checked':len(comparisons),'missing':missing,
                           'blocked_by':[r for r in comparisons if r['common_days']>=.99 and r['correlation']>=.99],
                           'top_correlation':sorted(comparisons,key=lambda r:-r['correlation'])[:5]}
    Path(output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))

def restore_old_exd(previous_overlap):
    import cel_grid37 as GG, cel_run13 as RR
    old=json.loads(Path(previous_overlap).read_text())
    names={r['name'] for item in old.values() for r in item['missing']}
    assert len(names)==5 and all(n.endswith('+exd') for n in names)
    mk,_=C7.market7();bundle=R9.Bundle(mk)
    assert all(b.day.max()<=LAST for tf in mk.bars.values() for b in tf.values())
    for name in sorted(names):
        path=RESTORED/name/'daily.parquet'
        assert not path.exists(), 'Refuse overwriting a restored reference'
        wc,wn=RR.wides13(bundle,GG.all_by_name37()[name])
        assert max(wc.dates)<=LAST
        R.save_series(path,wc,wn)
        print('restored development only',name,flush=True)

if __name__=='__main__' and len(sys.argv)>1 and sys.argv[1]=='--restore-overlap':
    restore_old_exd(sys.argv[2]);raise SystemExit(0)
if __name__=='__main__' and len(sys.argv)>1 and sys.argv[1]=='--overlap':
    audit_opened_development(sys.argv[2],sys.argv[3]);raise SystemExit(0)
if __name__=='__main__':
    level=.45
    if len(sys.argv)>2:
        assert sys.argv[2]=='wpa504p50'
        NAME=NAME.replace('wpa504p45','wpa504p50');level=.50
    q=read_dev(NAME); choices,details=selection()
    mk,rate=C7.market7(); mk=R9.Bundle(mk).market('dv')
    assert all(b.day.max()<=LAST for tf in mk.bars.values() for b in tf.values())
    result=calculate(mk,504,level); diffs={}
    for j,t in enumerate(D.TICKERS):
        z=q[q.ticker==t]; ix=np.searchsorted(result[0],z.date.values.astype('datetime64[D]'))
        for k,key,col in [(1,'P','pos'),(2,'G','g_close'),(3,'C','cost')]:
            diffs[key]=max(diffs.get(key,0),float(np.max(abs(result[k][ix,j]-z[col].values))))
    evidence={'candidate':NAME,'max_diff':diffs,'metrics':metrics(result,rate),'aggregate_saved':saved_aggregates(q),
              'halves':[metrics(result,rate,START,np.datetime64('2018-12-31')),
                        metrics(result,rate,np.datetime64('2019-01-01'),LAST)],
              'numerical_candidates_before_overlap':choices,'selection_detail':details,
              'leverage_max':float(abs(result[4]).sum(axis=1).max()/17),'future_perturb':{},
              'overlap_known_opened':{n:overlap(q,read_dev(n)) for n in (BASIS,S4W,CONTROL)}}
    for cutoff in (np.datetime64('2018-06-01'),np.datetime64('2020-06-01')):
        bad=copy.deepcopy(mk)
        for tf in bad.bars.values():
            for b in tf.values():
                for field in ('c','o','h','l'):getattr(b,field)[b.day>cutoff]*=1.5
                if b.div is not None:b.div[b.day>cutoff]*=2
        dd,cc=bad.ref['idx'];cc[dd>cutoff]*=1.5
        got=calculate(bad,504,level); use=result[0]<=cutoff
        evidence['future_perturb'][str(cutoff)]=max(float(np.max(abs(result[k][use]-got[k][use]))) for k in (1,2,3))
    assert max(diffs.values())<1e-12
    assert max(evidence['future_perturb'].values())<1e-12
    assert evidence['leverage_max']<=1.000000001
    Path(sys.argv[1] if len(sys.argv)>1 else '/tmp/proverka38_result.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in evidence.items() if k!='selection_detail'},ensure_ascii=False,indent=2))

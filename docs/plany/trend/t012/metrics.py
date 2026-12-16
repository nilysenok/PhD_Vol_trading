from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE.parent/'t011'))
"""T-011 admission tests and development attribution; no selection observations."""
from control import K,M,T,np,pd,START,S
from accept import GOAL,sha
import cel_itog_lib as IT
import json


def score(w,nxt,rate,m,y):
    p=K.stats_kal(w,m,y)
    p2=K.stats_kal(nxt,m,y)
    wr=M.ticker_rows(w,m,T).win_rate.mean()
    sh=M.sharpe(w,m,rate)
    g=M.lags('S3',dict(sharpe=sh,ret=p['ret_k'],dd=p['dd'],wr=wr))
    return dict(sharpe=sh,ret=p['ret_k'],dd=p['dd'],wr=float(wr),
                expo=p['expo'],sharpe_next=M.sharpe(nxt,m,rate),
                ret_next=p2['ret_k'],K=max(g.values()),shortfall=g)


def effect(f,w):
    delta=w.G-w.C-(f.w.G-f.w.C)
    changed=(np.abs(w.P-f.w.P)>1e-12)|(np.abs(delta)>1e-12)|(np.abs(w.C-f.w.C)>1e-12)
    years=f.ds.year
    rng=np.random.default_rng(131)
    dist=[]
    info={}
    for name,b in [('h1',years<2019),('h2',years>=2019)]:
        ix=f.row&b
        month=f.month[ix].asi8
        month=month-month[0]
        events=np.bincount(month,changed[ix].any(axis=1))>0
        inc=np.bincount(month,delta[ix].mean(axis=1)*100)
        n=len(events)
        starts=rng.integers(n,size=(10000,n//3))
        samples=(starts[:,:,None]+np.arange(3))%n
        denom=events[samples].sum((1,2))
        sums=(inc*events)[samples].sum((1,2))
        dist.append(np.divide(sums,denom,where=denom>0,out=np.full(len(sums),-np.inf)))
        info[name]=dict(months=int(events.sum()),stocks=int(changed[ix].any(axis=0).sum()),
            pp=float(inc[events].mean()) if events.any() else None,
            series=inc.tolist(),affected=events.tolist())
    d=np.sort(np.minimum(*dist))
    for label,i in [('q3',166),('q30',16)]:
        info[label]=float(d[i]) if np.isfinite(d[i]) else None
    info['year_out_pp']={str(y):float(delta[f.row&(years!=y)].sum()/17*100) for y in range(2015,2022)}
    info['cells']=int(changed[f.row].sum())
    return info


def analyze(f,w,nxt,pos):
    years=f.ds.year
    scores={}
    masks=[('full',7,f.row),('h1',4,f.row&(years<2019)),('h2',3,f.row&(years>=2019))]
    for y in range(2015,2022):
        masks.extend([(str(y),1,years==y),('omit'+str(y),6,f.row&(years!=y))])
    for label,n,m in masks:
        c=score(w,nxt,f.m.rate,m,n)
        a=score(f.w,f.nxt,f.m.rate,m,n)
        c['dr']=c['ret']-a['ret']
        c['dn']=c['ret_next']-a['ret_next']
        scores[label]=c
    test=effect(f,w)
    cap=pd.DataFrame({t:pd.Series(pos[t],index=f.labels[t]) for t in T}).ffill().fillna(0.)
    maxpos=cap.sum(axis=1).max()/3
    stock=cap.max().max()/3
    if not np.isfinite(cap.values).all() or cap.min().min()<0: raise ValueError('bad position')
    fail=[]
    if maxpos>1+1e-10 or stock>.5+1e-10 or w.P.sum(axis=1).max()>17+1e-9: fail.append('capital')
    if not test['cells']: fail.append('duplicate')
    for half in ('h1','h2'):
        t=test[half]
        if t['months']<12 or t['stocks']<3: fail.append('coverage_'+half)
        if t['pp'] is not None and t['pp']<=0: fail.append('effect_'+half)
        if scores[half]['dr']<=0: fail.append('return_'+half)
    for k in ('full','h1','h2'):
        if scores[k]['sharpe']<=0: fail.append('sharpe_'+k)
    if scores['full']['sharpe_next']<.5*scores['full']['sharpe']: fail.append('next')
    if min(test['year_out_pp'].values())<=0: fail.append('omit_year')
    if test['q3'] is None or test['q3']<=0: fail.append('bootstrap')
    return dict(metrics=scores,gate=test,peak=maxpos,stock=stock,fail=fail)


def check_peer(num):
    rdir=HERE/f'R{num}'
    d=json.loads((rdir/'result.json').read_text())
    peer=json.loads((HERE/f'peer/{num}.json').read_text())
    for name,x in d.items():
        p=peer['candidates'][name]
        assert sha(rdir/(name+'.parquet'))==p['sha256']==x['sha256']
        for k in ('full','h1','h2'):
            a=x['metrics'][k]
            z=p['metrics'][k]
            for j in ('ret','sharpe','dd','wr'):
                assert abs(a[j]-z['candidate'][j])<1e-10,(k,j,a[j],z['candidate'][j])
            assert abs(a['sharpe_next']-z['sharpe_next'])<1e-10 and abs(a['dr']-z['ret_delta'])<1e-10
            if k!='full':
                t=x['gate'][k]
                assert t['months']==z['affected_months'] and t['stocks']==z['affected_tickers']
                if t['months']:assert abs(t['pp']-z['monthly_effect_mean_affected'])<1e-10
        for year,val in p['leave_one_year'].items():
            assert abs(x['metrics']['omit'+year]['dr']-val['ret_delta'])<1e-10
        a=x['gate']['q3']
        b=p['bootstrap']['lower_quantile']
        assert a==b or (a is not None and b is not None and abs(a-b)<1e-10)
    print("PASS independent metrics, coverage, 7 exclusions and bootstrap",num)


if __name__=='__main__':
    import sys
    check_peer(int(sys.argv[1]))

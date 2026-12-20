"""Reconstruct calendar and partial coefficients on previous complete observations."""
from datetime import date
from math import fsum,isfinite,log,sqrt
import json
import numpy as np
from k12dev import NAMES
from .stable import estimate
from .screen import opportunity


def reconstruct(p,view):
    p.dates={}
    for lag in (0,1):
        times=p.dates[lag]={}
        seen=set()
        prior=0.
        for i in range(len(p.calendar)):
            item=times[i]=dict(source=0,age=0,rate=0.,prior=prior,f=0.)
            if i<lag or p.calendar[i-lag].date()<date(2015,1,1):
                continue
            at=p.calendar[i-lag].date()
            before=view(at)
            if not before:
                continue
            a,b=before
            assert a[0]<b[0]<at
            item['age']=(p.calendar[i].date()-b[0]).days
            item['rate']=float(b[1])
            if b[0] in seen:
                continue
            seen.add(b[0])
            if item['age']<=7 and (b[0]-a[0]).days<=7:
                f=log(float(b[1])/float(a[1]))
                codes=tuple(log(float(b[k])/float(a[k]))-f for k in range(2,6))
                prior=f
                item.update(source=b[0].toordinal(),f=f,codes=codes,m=fsum(codes)/4)


def history(p,i,j,lag):
    rows=[]
    for t in range(i-1,max(0,i-121),-1):
        d=p.dates[lag][t]
        if not d['source']:
            continue
        a,b=p.close[t-1:t+1,j,45]
        x,y=p.market[t-1:t+1,45,3]
        if isfinite(a+b+x+y):
            rows.append((d['f'],d['m'],log(b/a)-log(y/x)))
        if len(rows)==60:
            break
    if len(rows)!=60:
        return None,None
    f,m,r=zip(*rows)
    def center(v):
        return [s-fsum(v)/60 for s in v]
    def cross(a,b):
        return fsum(u*v for u,v in zip(a,b))
    def enough(v,x):
        return min(v)!=max(v) and sqrt(cross(x,x)/60)>2.**-26*max(map(abs,v))
    x,z,y=map(center,(f,m,r))
    if not enough(f,x):
        return None,None
    beta=cross(x,y)/cross(x,x)
    b=cross(x,z)/cross(x,x)
    a=fsum(m)/60-b*fsum(f)/60
    u=[g-b*h for g,h in zip(z,x)]
    if not enough(m,z) or not enough(m,u):
        return beta,None
    theta=cross(u,[g-beta*h for g,h in zip(y,x)])/cross(u,u)
    return beta,(a,b,theta)


def observation(p,i,j,lag):
    d=p.dates[lag][i]
    beta,partial=history(p,i,j,lag)
    current=d['source']>0
    controls=(d['rate'],d['f'],d['prior'],d['age'],current,beta or 0.,*(partial or (0.,0.,0.)))
    if not current or partial is None:
        return (*controls,0.),(0.,)*6,('no_update' if not current else 'no_beta' if beta is None else 'no_partial')
    a,b,theta=partial
    gap=d['m']-a-b*d['f']
    g=round(float(theta*gap),10)
    name='positive' if g>0 else 'negative' if g<0 else 'zero'
    return (*controls,1.),(*d['codes'],gap,theta*gap),name


def verify_screen(p,folder,features):
    with np.load(folder/'opportunities.npz') as data:
        book,x,z=data['X'],data['x'],data['z']
    expected=np.column_stack(np.where(p.raw[0][p.first:]))
    assert np.array_equal(expected,np.column_stack([book['day'],book['j']]))
    assert x.shape[:2]==z.shape[:2]==(2,len(book))
    rows={0:[],1:[]}
    for lag in rows:
        for r,v,u in zip(book,x[lag],z[lag]):
            i,j=p.first+int(r['day']),int(r['j'])
            hour=int(p.raw[1][i,j])
            assert hour==r['buy']
            old,new=features(p,i,j,hour,lag)
            assert np.allclose(old,v,rtol=1.e-9,atol=1.e-10)
            assert np.allclose(new,u,rtol=1.e-9,atol=1.e-10)
            rows[lag].append(opportunity(p,r,tuple(v),tuple(u)))
    report=json.loads((folder/'screen.json').read_text())
    output,forecasts,folds,ok=estimate(rows)
    assert report['comparisons']==output and report['ok']==ok
    assert (report['count'],report['filled'])==(len(book),(book['q']>0).sum())
    assert json.loads((folder/'folds.json').read_text())==json.loads(json.dumps(folds))
    for k,data in forecasts.items():
        assert [list(r) for r in data]==json.loads((folder/(k+'.json')).read_text())
    p.screen_book=book
    p.screen_ok=ok


def delay_proof(folder):
    from audit import amount,integer
    def debit(row,q):
        paid=amount(row['o'],q,2)
        return integer(paid)+integer(paid/2000)
    lag=json.loads((folder/'comparison.json').read_text())['lag']
    with np.load(folder/'base.npz') as first,np.load(folder/'late.npz') as later:
        for k,r in lag.items():
            n={key:0 for key in r}
            for a,b in zip(first[k],later[k]):
                assert (a['day'],a['j'],a['buy']+1)==(b['day'],b['j'],b['buy'])
                n['base_guard']+=int(a['status']=='guard')
                n['late_guard']+=int(b['status']=='guard')
                delta=int(b['net'])-int(a['net'])
                n['delta']+=delta
                q=min(int(a['q']),int(b['q']))
                if q:
                    n['both']+=1
                    n['changed']+=int(a['o']!=b['o'])
                    change=debit(a,q)-debit(b,q)
                    def credit(row):
                        v=amount(row['x'],q,-2)
                        return integer(v)-integer(v/2000)
                    n['buy_effect']+=change
                    exit_change=credit(b)-credit(a)
                    n['sell_effect']+=exit_change
                    change+=exit_change
                    n['price']+=change
                    n['size']+=delta-change
                elif a['q']:
                    n['lost']+=1
                    n['missed']-=delta
                elif b['q']:
                    n['new']+=1
                    n['added']+=delta
            for key,v in n.items():
                assert v/(100 if key in ('price','size','added','missed','delta','buy_effect','sell_effect') else 1)==r[key]

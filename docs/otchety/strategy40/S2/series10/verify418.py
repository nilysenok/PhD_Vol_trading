"""Reconstruct prior slopes by scanning backwards, verify daily availability and every order."""
import json
from datetime import date
from math import isfinite,log,log1p,fsum
from statistics import median,mean,stdev
import numpy as np
from k12dev import NAMES
from book import Scenario
from series04.verify import settled
from series05.verify import split_replay
from series07.verify_wait import base,protect
from series07.verify_final import flow_check
from .registry import BOOKS,CONTRASTS,BANDS
from .screen import opportunity,describe


def reconstruct(p,view):
    updates={}
    for lag in (0,1):
        previous=set()
        mapping=updates[lag]={}
        for i in range(lag,len(p.calendar)):
            on=p.calendar[i-lag].date()
            if on<date(2015,1,1):
                continue
            rows=view(on)
            if not rows:
                continue
            (d1,v1),(d2,v2)=rows
            assert d1<d2<on
            if d2 in previous:
                continue
            previous.add(d2)
            age=(p.calendar[i].date()-d2).days
            if age<=7 and (d2-d1).days<=7:
                mapping[i]=(d2,age,log(float(v2)/float(v1)))
    p.updates=updates


def estimate(p,i,j,lag):
    updates=p.updates[lag]
    if i not in updates:
        return 'no_update',False,False,(0.,)*5
    x,y=[],[]
    for t in range(i-1,max(0,i-121),-1):
        if t in updates:
            a,b=p.close[t-1:t+1,j,45]
            c,d=p.market[t-1:t+1,45,3]
            if isfinite(a+b+c+d):
                y.append(log(b/a)-log(d/c))
                x.append(updates[t][2])
                if len(x)==60:
                    break
    if len(x)<60 or min(x)==max(x):
        return 'no_beta',False,False,(0.,)*5
    xbar=fsum(x)/60
    ybar=fsum(y)/60
    beta=fsum((a-xbar)*(b-ybar) for a,b in zip(x,y))/fsum((a-xbar)**2 for a in x)
    _,age,f=updates[i]
    g=round(beta*f,10)
    z=round(float(p.raw[2][1][i,j]),10)
    band='full' if g<=z else 'partial' if g<=0 else 'support'
    return band,g<0,beta>0,(1.,f,beta,f*beta,float(age))


def old_x(p,i,j,h):
    moves={}
    for k in range(len(NAMES)):
        if k!=j and all(isfinite(x) for x in p.close[i,k,h-3:h]):
            moves[NAMES[k]]=log(p.close[i,k,h-1]/p.open[i,k,h-3])
    sets=['SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM']
    group=next((s.split() for s in sets if NAMES[j] in s.split()),[])
    others=[moves[k] for k in group if k in moves]
    typical=median(moves.values()) if moves else 0.
    m=log(p.market[i,h-1,3]/p.market[i,h-3,0])
    vol=sum(p.close[i,j,u]*p.volume[i,j,u] for u in range(h-3,h))
    y=p.close[i-50:i,j,45]
    z=(y[-1]-mean(y))/stdev(y)
    return (p.raw[2][1][i,j],p.raw[2][2][i,j],h,m if isfinite(m) else 0.,typical,
            median(others) if others else typical,log1p(vol),z,not isfinite(m),not moves,not others)


def analyze(p,folder):
    p.raw=base(p)
    p.answers={(i,j,h):estimate(p,i,j,h) for i,j in zip(*np.where(p.raw[0])) for h in (0,1)}
    with np.load(folder/'opportunities.npz') as data:
        book=data['T']
        x=data['x']
        z=(data['z'],data['late'])
    expected=np.column_stack(np.where(p.raw[0][p.first:]))
    assert np.array_equal(expected,np.column_stack([book['day'],book['j']]))
    assert len(book)==len(x)==len(z[0])==len(z[1])
    report=json.loads((folder/'screen.json').read_text())
    available={(p.days[int(r['day'])].date(),NAMES[int(r['j'])]) for r,a,b in zip(book,*z)
               if a[0]==1 and b[0]==1}
    for lag,timing in enumerate(('t','late')):
        rows=[]
        for r,v,u in zip(book,x,z[lag]):
            i,j=p.first+int(r['day']),int(r['j'])
            hour=int(p.raw[1][i,j])
            assert hour==r['buy']
            assert np.allclose(old_x(p,i,j,hour),v,rtol=1e-10,atol=1e-11)
            assert np.allclose(p.answers[i,j,lag][-1],u,rtol=1e-10,atol=1e-11)
            rows.append(opportunity(p,r,tuple(v),tuple(u)))
        summary,predictions=describe(rows,available)
        forecasts=json.loads((folder/(timing+'.json')).read_text())
        assert [list(row) for row in predictions]==forecasts
        assert report['comparisons'][timing]==summary
    expected_ok=all(t[part] is not None and
        all(t[part][k]['net']>0 and t[part][k]['new_mse']<t[part][k]['base_mse'] for k in ('IX','JQ'))
        for t in report['comparisons'].values() for part in ('pre','post'))
    assert report['ok']==expected_ok
    p.screen_book=book
    p.screen_ok=expected_ok


def verify418(p,sig):
    def choice(key,i,j,h):
        band,_,up,_=p.answers[i,j,int(key in 'LMN')]
        if band in ('no_beta','no_update'):
            return h,True
        if key in 'AL':
            return h,band=='support'
        if key in 'BM':
            return h,band in ('partial','support')
        return h,key!='U' or up
    entry=protect(p,sig,p.raw,BOOKS,choice,{})
    def expected(k,i,j,o,q,cost,cfg,limit):
        assert limit==224
        if k=='V' or (k in 'CN' and p.answers[i,j,int(k=='N')][1]):
            return 62
        return 224
    p.expected=expected
    p.payouts={}
    cfg=Scenario()
    wallet=np.minimum(cfg.reserve,settled(p.screen_book,cfg,len(p.days)))
    split_replay(p,sig,p.screen_book,'T',cfg,entry['T'],wallet)
    def prove(b,v,cfg):
        for k,r in CONTRASTS:
            flow_check(p,b[k],b[r],v[k]['vs_'+r],cfg)
        for k in 'ABCLMN':
            compare_bands(p,k,b[k],b['T'],v[k])
            if k in 'ABC':
                assert v[k]['screen_ok']==p.screen_ok
        for a,bkey in [('A','B'),('B','T'),('L','M'),('M','T')]:
            assert np.all(b[a]['q']<=b[bkey]['q'])
        if cfg==Scenario():
            y=b['T']
            for field in ('day','j','buy'):
                assert np.array_equal(y[field],p.screen_book[field])
            common=(y['q']>0)&(p.screen_book['q']>0)
            for field in ('guard','o','sell','x'):
                assert np.array_equal(y[field][common],p.screen_book[field][common])
    p.prove_pairs=prove
    return entry


def compare_bands(p,key,x,y,t):
    lag=int(key in 'LMN')
    dates=[set(),set()]
    changed=[set(),set()]
    fields='n eligible net common shares moved term size added extra lost missed'.split()
    counts={label:{f:[0,0] for f in fields} for label in BANDS}
    for a,b in zip(x,y):
        d,j=int(a['day']),int(a['j'])
        i=d+p.first
        half=int(d>=p.split)
        state=p.answers[i,j,lag][0]
        if b['q'] and state in ('support','partial','full'):
            day=p.updates[lag][i][0]
            dates[half].add(day)
            if b['sell']!=a['sell']:
                changed[half].add(day)
        both=a['q']>0
        assert not both or (a['q']==b['q'] and a['o']==b['o'])
        row=[1,b['q']>0,b['net'],both,a['q'],both and a['sell']!=b['sell'],
             a['net']-b['net'] if both else 0,0,0,0,not both and b['q']>0,b['net'] if not both else 0]
        for f,value in zip(fields,row):
            counts[state][f][half]+=int(value)
    for label,record in counts.items():
        for f,pair in record.items():
            factor=100 if f in ('net','term','size','extra','missed') else 1
            assert np.array_equal([v/factor for v in pair],t['bands'][label][f])
    assert list(map(len,dates))==t['updates'] and list(map(len,changed))==t['switches']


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
                    assert (a['sell'],a['x'])==(b['sell'],b['x'])
                    n['both']+=1
                    n['changed']+=int(a['o']!=b['o'])
                    change=debit(a,q)-debit(b,q)
                    n['price']+=change
                    n['size']+=delta-change
                elif a['q']:
                    n['lost']+=1
                    n['missed']-=delta
                elif b['q']:
                    n['new']+=1
                    n['added']+=delta
            for key,v in n.items():
                assert v/(100 if key in ('price','size','added','missed','delta') else 1)==r[key]

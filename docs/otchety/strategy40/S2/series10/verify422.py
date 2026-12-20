"""Reconstruct decisions without looking up any future sale at the observation time."""
from datetime import datetime,time,timedelta
from math import fsum,isfinite,log
import json
import numpy as np
from audit import integer,amount
from k12dev import NAMES,GRID
from book import Scenario
from series04.verify import reserve,settled
from series05.verify import split_replay
from series07.verify_wait import base,protect
from series07.verify_final import flow_check
from .verify418 import reconstruct as previous,delay_proof
from .screen import CLOCK,Opportunity
from .models import describe
from .rules422 import BOOKS,CONTRASTS,BANDS


def reconstruct(p,view):
    previous(p,view)
    p.on_buy={}
    for lag in (0,1):
        for i in range(p.first,len(p.calendar)):
            facts=view(p.calendar[i-lag].date())
            if facts:
                p.on_buy[i,lag]=facts[-1][0]


def fit(p,i,j,lag):
    if (i,lag) not in p.on_buy:
        return None
    days=[]
    for t in range(i-1,max(0,i-121),-1):
        if t not in p.updates[lag]:
            continue
        a,b=p.close[t-1:t+1,j,45]
        c,d=p.market[t-1:t+1,45,3]
        if isfinite(a+b+c+d):
            days.append((p.updates[lag][t][2],log(b/a)-log(d/c)))
        if len(days)==60:
            break
    if len(days)<60:
        return None
    x,y=zip(*days)
    if min(x)==max(x):
        return None
    a,b=fsum(x)/60,fsum(y)/60
    return fsum((s-a)*(t-b) for s,t in days)/fsum((v-a)**2 for v in x)


def latest(p,i,j,lag,t):
    slope=p.fitted[i,j,lag]
    if slope is not None and i+t in p.updates[lag]:
        day,age,f=p.updates[lag][i+t]
        if day>p.on_buy[i,lag]:
            return (1.,f,slope,f*slope,float(age)),day.toordinal()
    return (0.,)*5,0


def plan(p,k,i,j):
    lag=int(k in 'LMN')
    key=dict(L='A',M='B',N='C').get(k,k)
    goal=p.raw[2][0][i,j]
    if key in 'UW':
        return (1 if key=='U' else 4),0,0,False,'no_update'
    horizon=4 if key=='V' else 8
    seen=[]
    band='no_beta' if p.fitted[i,j,lag] is None else 'no_update'
    for a in range(1,horizon+1):
        v=p.close[i+a,j,1]
        if not isfinite(v):
            continue
        if v>=goal:
            return a,seen[0][0] if seen else 0,0,True,('hit' if not seen and a<=4 else band)
        if a>4:
            continue
        obs,number=latest(p,i,j,lag,a)
        if number:
            sign=round(float(obs[3]),10)
            if not seen:
                band='negative' if sign<0 else 'positive' if sign>0 else 'zero'
            seen.append((number,sign))
        losses=[t for t,g in seen if g<0]
        if losses and (key=='A' or (key=='B' and a==4)):
            return a,seen[0][0],losses[0],False,band
        if key=='C' and a==4 and seen and (not losses or seen[-1][1]<=0):
            return a,seen[0][0],seen[-1][0],False,band
    return horizon,seen[0][0] if seen else 0,0,False,band


def price_row(p,r,x,z):
    d,j,h=int(r['day']),int(r['j']),int(r['buy'])
    i=d+p.first
    hour,target=p.raw[1][i,j],p.raw[2][0][i,j]
    assert h==hour and r['q']>0
    current=p.close[i+1,j,1]
    assert current<target
    market=p.market[i+1,1,3]/p.market[i,h,0]
    old=(*[x[i,j] for x in p.raw[2][1:]],h,log(r['o']/target),log(current/target),
         log(current/r['o']),log(market) if isfinite(market) else 0.,float(not isfinite(market)))
    assert np.allclose(old,x,rtol=1.e-10,atol=1.e-11)
    t=next(t for t in range(8,53) if isfinite(p.open[i+1,j,t]))
    def net(o):
        paid=amount(o,r['q'],-2)
        return integer(paid)-integer(paid/2000)
    gross=10000.*(net(r['x'])-net(p.open[i+1,j,t]))/int(r['debit'])
    midnight=datetime.combine(p.days[d+1].date(),time.min,tzinfo=CLOCK)
    now=midnight+timedelta(minutes=int(GRID[2]))
    end,slot=divmod(int(r['sell']),54)
    until=datetime.combine(p.days[d+end].date(),time.min,tzinfo=CLOCK)+timedelta(minutes=int(GRID[slot]))
    return Opportunity(NAMES[j],tuple(x),tuple(z),now,midnight,now,now+timedelta(microseconds=1),
                       midnight+timedelta(minutes=int(GRID[t])),until,until+timedelta(minutes=10),gross,0.,0.)


def analyze(p,folder):
    raw=base(p)
    p.raw=(reserve(p,raw[0],8),*raw[1:])
    p.fitted={(i,j,h):fit(p,i,j,h) for i,j in zip(*np.where(p.raw[0])) for h in (0,1)}
    with np.load(folder/'opportunities.npz') as data:
        book,x,z=data['T'],data['x'],data['z']
    expected=np.column_stack(np.where(p.raw[0][p.first:]))
    assert np.array_equal(expected,np.column_stack([book['day'],book['j']]))
    i,j=book['day']+p.first,book['j']
    eligible=book[(book['q']>0)&(p.close[i+1,j,1]<p.raw[2][0][i,j])]
    assert x.shape[:2]==z.shape[:2]==(2,len(eligible))
    report=json.loads((folder/'screen.json').read_text())
    assert (report['count'],report['filled'])==(len(book),(book['q']>0).sum())
    available={(p.days[int(r['day'])+1].date(),NAMES[int(r['j'])]) for r,a,b in zip(eligible,*z)
               if a[0]==1 and b[0]==1}
    for lag,timing in enumerate(('t','late')):
        rows=[]
        for r,v,u in zip(eligible,x[lag],z[lag]):
            i,j=p.first+int(r['day']),int(r['j'])
            assert np.allclose(latest(p,i,j,lag,1)[0],u,rtol=1.e-10,atol=1.e-11)
            rows.append(price_row(p,r,v,u))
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


def verify422(p,sig):
    template=dict(sig)
    for k in BOOKS:
        assert (sig[k+'anchor']==440).all()
        template[k+'anchor']=np.full_like(sig[k+'anchor'],224)
    entry=protect(p,template,p.raw,BOOKS,lambda k,i,j,h:(h,True),{})
    for k in BOOKS:
        assert np.array_equal(sig[k+'entry'],entry[k])
    def expected(k,i,j,o,q,cost,cfg,limit):
        assert limit==440
        return plan(p,k,i,j)[0]*54+8
    p.expected=expected
    p.payouts={}
    cfg=Scenario()
    wallet=np.minimum(cfg.reserve,settled(p.screen_book,cfg,len(p.days)))
    split_replay(p,sig,p.screen_book,'T',cfg,entry['T'],wallet)
    def prove(b,v,cfg):
        for k,r in CONTRASTS:
            flow_check(p,b[k],b[r],v[k]['vs_'+r],cfg)
        for k in BOOKS:
            check(p,k,b[k],b['T'],b['U'],v[k])
            if k in 'ABC':
                assert v[k]['screen_ok']==p.screen_ok
        if cfg==Scenario():
            y=b['T']
            for field in ('day','j','buy'):
                assert np.array_equal(y[field],p.screen_book[field])
            common=(y['q']>0)&(p.screen_book['q']>0)
            for field in ('guard','o','sell','x','fact','hit'):
                assert np.array_equal(y[field][common],p.screen_book[field][common])
    p.prove_pairs=prove
    return entry


def check(p,key,x,y,u,t):
    dates=[set(),set()]
    changes=[set(),set()]
    bands={s:np.zeros((2,6),np.int64) for s in BANDS}
    paths={s:np.zeros((2,4),np.int64) for s in ('hit','missing','never')}
    gaps=np.zeros((4,2),int)
    clock=np.zeros((4,2),int)
    for a,b,short in zip(x,y,u):
        d,j=int(a['day']),int(a['j'])
        assert all(a[k]==b[k] for k in ('day','j','q','o','buy','guard','posted','debit'))
        i=d+p.first
        half=int(d>=p.split)
        assert a['release']==d+8
        different=int(a['sell']!=b['sell'])
        if not a['q']:
            assert not a['cause'] and not a['fact'] and not a['hit']
            band='refused'
        else:
            h,first,cause,hit,band=plan(p,key,i,j)
            assert (h,first,cause,hit)==(a['sell']//54,a['fact'],a['cause'],a['hit'])
            if first:
                dates[half].add(first)
            if cause:
                changes[half].add(cause)
            if key in 'ABCLMN':
                assert different==bool(cause)
            values=p.close[i+1:i+9,j,1]
            goal=p.raw[2][0][i,j]
            path='hit' if any(v>=goal for v in values) else 'never' if all(map(isfinite,values)) else 'missing'
            paths[path][half]+=[1,a['net'],max(-int(a['net']),0),different]
            if not isfinite(values[0]):
                clock[3,half]+=1
            if values[0]<goal:
                gaps[int(b['sell']!=b['due'])+2*int(short['sell']!=62),half]+=1
                clock[:3,half]+=[1,int(p.days[d].year!=p.days[d+1].year),int(d+1==p.split)]
        bands[band][half]+=[1,int(b['q']>0),int(b['net']),int(a['net']),int(a['q']>0),different]
    for name,r in paths.items():
        for i,col in enumerate(('n','net','loss','changes')):
            assert np.array_equal(r[:,i]/(100 if i in (1,2) else 1),t['paths'][name][col])
    if key=='T':
        assert np.array_equal(gaps,t['delays'])
        assert np.array_equal(clock,[t[k] for k in ('morning','next_year','next_half','missing_c1')])
    if key not in 'ABCLMN':
        return
    for name,r in bands.items():
        for i,col in enumerate(('n','eligible','net','own','filled','changed')):
            assert np.array_equal(r[:,i]/(100 if i in (2,3) else 1),t['bands'][name][col])
    assert list(map(len,dates))==t['updates'] and list(map(len,changes))==t['switches']
    total=sum(bands[h] for h in ('positive','negative','zero'))
    assert np.array_equal(total[:,3]/100,t['own_available']) and np.array_equal(total[:,4],t['valid_count'])

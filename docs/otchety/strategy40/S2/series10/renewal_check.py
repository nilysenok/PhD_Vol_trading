"""Renewal opportunity set reconstructed before examining either sale."""
from datetime import datetime,time,timedelta
from math import log,isfinite
from statistics import median
from collections import defaultdict
import json
import numpy as np
from audit import integer,amount
from k12dev import NAMES,GRID
from series04.verify import reserve
from series07.verify_wait import base
from series03.verify_orders import up
from .screen import CLOCK,Opportunity
from .rebalance_model import estimate_all
from .reshuffle_check import reconstruct


def event(p,i,j):
    n=np.flatnonzero(p.evening[i:i+4,j])
    return int(n[0])+i if len(n) else -1


def opening(p,i,j):
    def cash(t):
        return sum(float(p.volume[t,j,h])*p.close[t,j,h] for h in (0,1))
    seen=[]
    for t in range(i-1,max(-1,i-41),-1):
        a=cash(t)
        if p.present[t,j,:2].all() and isfinite(a) and a>0:
            seen.append(a)
        if len(seen)==20:
            break
    full=bool(p.present[i,j,0] and p.present[i,j,1])
    rate=log(p.close[i,j,1]/p.open[i,j,0]) if full else 0.
    valid=full and len(seen)==20 and isfinite(cash(i)) and cash(i)>0
    size=cash(i)/median(seen) if valid else 0.
    return rate,size,not full,not valid,round(rate,10)<=-.0014 and size>=2.


def seasonal(d):
    return next((u for u in range(1,7) for t in [d+timedelta(days=u)]
                if t.isoweekday()==5 and 15<=t.day<=21 and t.month in (3,6,9,12)),0)


def length(p,k,i,j):
    if k in ('X','U') or event(p,i,j)>=0:
        return 4
    if k=='T':
        return 8
    t=i+4
    d=p.calendar[t].date()
    lag=int(k in 'LMN')
    code,a,r,days,q=p.sched[t,lag]
    if k in 'PQR':
        days=seasonal(d)
    elif not code or (k in 'HJK')!=(a==r==0):
        return 8
    elif k in 'VWZ' and p.sched[i,lag][0]!=code:
        return 8
    if not 0<days<7:
        return 8
    if k in ('A','L','P','H','V'):
        return 4
    for now in range(t,i+8):
        elapsed=(p.calendar[now].date()-d).days
        if k in ('B','M','Q','J','W'):
            if elapsed<days and opening(p,now,j)[4]:
                return now-i
        elif elapsed>=days and p.close[now,j,1]>=p.raw[2][0][i,j]:
            return now-i
    return 8


def price_row(p,r,x,z,lag):
    d,j,h=int(r['day']),int(r['j']),int(r['buy'])
    i=d+p.first
    hour,target=p.raw[1][i,j],p.raw[2][0][i,j]
    assert h==hour and r['q']>0 and r['sell']//54==8
    now=i+4
    current=p.close[now,j,1]
    obs=isfinite(current)
    market=p.market[now,1,3]/p.market[i,h,0]
    code,a,b,left,q=p.sched[now,lag]
    day=p.calendar[now].date()
    old=(*[v[i,j] for v in p.raw[2][1:]],h,log(r['o']/target),
         log(current/target) if obs else 0.,log(current/r['o']) if obs else 0.,
         log(market) if isfinite(market) else 0.,not obs,not isfinite(market),*opening(p,now,j),
         *(day.isoweekday()==k for k in range(1,6)),day.day,day.month,
         (day-p.calendar[i].date()).days,bool(seasonal(day)),code!=0 and p.sched[i,lag][0]==code,code!=0)
    assert np.allclose(old,x,rtol=1.e-10,atol=1.e-11)
    assert np.array_equal([a>0 or b>0,a,b,left,0<left<7],z)
    t=next(t for t in range(8,53) if isfinite(p.open[now,j,t]))
    def net(o):
        paid=amount(o,r['q'],-2)
        return integer(paid)-integer(paid/2000)
    gross=10000.*(net(r['x'])-net(p.open[now,j,t]))/int(r['debit'])
    assert r['short_sell']==t and r['screen_value']==gross
    midnight=datetime.combine(day,time.min,tzinfo=CLOCK)
    clock=midnight+timedelta(minutes=int(GRID[2]))
    end,slot=divmod(int(r['sell']),54)
    until=datetime.combine(p.days[d+end].date(),time.min,tzinfo=CLOCK)+timedelta(minutes=int(GRID[slot]))
    return Opportunity(NAMES[j],tuple(x),tuple(z),clock,midnight,clock,clock+timedelta(microseconds=1),
                       midnight+timedelta(minutes=int(GRID[t])),until,until+timedelta(minutes=10),gross,0.,0.)


def validate_groups(p,folds,rows):
    done=defaultdict(list)
    for r in rows:
        done[r.day].append(r.known.date())
    assert len(done)==len(folds)
    for fold,d in zip(folds,sorted(done)):
        assert d.isoformat()==fold['day'] and fold['samples']==len(done[d])
        current={source[d] for source in p.notice.values() if d in source}
        earlier={a for a in done if max(done[a])<d}
        exclude={a for a in earlier for source in p.notice.values() if source.get(a) in current}
        dates=earlier-exclude
        assert fold['purged']==len(exclude) and fold['blocked']==sorted(current)
        assert fold['dates']==len(dates) and fold['rows']==sum(len(done[a]) for a in dates)
        for lag in (0,1):
            on=[a for a in dates if a in p.notice[lag]]
            sources={p.notice[lag][a] for a in on}
            assert fold['train_sources'][lag]==sorted(sources) and not sources&current
            assert fold['observed'][lag]==[sum(len(done[a]) for a in on),len(on)]


def analyze(p,folder):
    raw=p.short=base(p)
    p.raw=(reserve(p,raw[0],8),*raw[1:])
    p.evening=reserve(p,up(p)[2],5)
    with np.load(folder/'opportunities.npz') as data:
        book,x,z=data['T'],data['x'],data['z']
    expected=np.column_stack(np.where(p.raw[0][p.first:]))
    assert np.array_equal(expected,np.column_stack([book['day'],book['j']]))
    eligible=[]
    for r in book:
        t=event(p,p.first+int(r['day']),r['j']) if r['q'] else -1
        assert r['nday']==(-1 if t<0 else t-p.first)
        if t<0 and r['q']:
            eligible.append(r)
        else:
            assert not r['short_sell'] and not r['screen_value']
    assert x.shape[:2]==z.shape[:2]==(2,len(eligible))
    rows={lag:[price_row(p,r,v,u,lag) for r,v,u in zip(eligible,x[lag],z[lag])] for lag in (0,1)}
    report=json.loads((folder/'screen.json').read_text())
    output,forecasts,folds,ok,checks=estimate_all(p,rows)
    assert json.loads((folder/'weights.json').read_text())==json.loads(json.dumps(checks))
    assert report['comparisons']==output and report['ok']==ok
    assert (report['count'],report['filled'],report['renewals'])==(len(book),(book['q']>0).sum(),len(eligible))
    stored=json.loads((folder/'folds.json').read_text())
    assert stored==json.loads(json.dumps(folds))
    validate_groups(p,stored,rows[0])
    for k,data in forecasts.items():
        assert [list(r) for r in data]==json.loads((folder/(k+'.json')).read_text())
    p.screen_book=book
    p.screen_ok=ok

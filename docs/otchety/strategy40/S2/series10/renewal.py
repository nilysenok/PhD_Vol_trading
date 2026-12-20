"""Calendar boundary frozen on the fourth morning. Later observations can only change a current order."""
from datetime import date,timedelta,datetime,time
from dataclasses import replace
from math import log,isfinite
import numpy as np
from series07.rules332 import later,evening,block,source,install
from series07.at_open import mixed
from book import Scenario,price,charge
from k12dev import NAMES,GRID
from .reshuffle import obtain
from .screen import Opportunity,CLOCK

BOOKS='ABCTUXLMNPQRHJKVWZ'
GROUPS=[tuple(BOOKS.replace('X','')),('X',)]
SLOTS=('ALPHV','BMQJW','CNRKZ')
BANDS=('refused','N','unknown','effective','empty','cleaned','far','known','fresh')


def periodic(d):
    if d.month%3 or d.day>=21:
        return 0
    start=date(d.year,d.month,15)
    return (start-d).days+(4-start.weekday())%7


def market_order(p,t,j):
    x=p.close[max(0,t-40):t+1,j,:2]
    v=p.volume[max(0,t-40):t+1,j,:2]
    good=p.present[max(0,t-40):t+1,j,:2].all(1)
    cash=(x*v).sum(1)
    valid=good&np.isfinite(cash)&(cash>0)
    old=cash[:-1][valid[:-1]][-20:]
    ratio=cash[-1]/np.median(old) if valid[-1] and len(old)==20 else None
    gap=log(x[-1,1]/p.open[t,j,0]) if good[-1] else None
    trigger=gap is not None and ratio is not None and round(gap,10)<=-.0014 and ratio>=2.
    return (gap or 0.,ratio or 0.,gap is None,ratio is None,trigger)


def phase(p,i,lag):
    t=i+4
    code,a,r,left,_=p.reg[lag][t]
    if code and a+r:
        if left>6:
            return 'far'
        return 'known' if code==p.reg[lag][i,0] else 'fresh'
    return p.band[lag][t]


def schedule(p,key,i,j):
    if key in 'UX':
        return 4
    if later(p.n,i,j)>=0:
        return 4
    if key=='T':
        return 8
    lag=int(key in 'LMN')
    t=i+4
    now=p.calendar[t].date()
    if key in 'PQR':
        left=periodic(now)
    else:
        code,a,r,left,_=p.reg[lag][t]
        if (key in 'HJK')!=(a+r==0) or (key in 'VWZ' and code!=p.reg[lag][i,0]):
            return 8
    if not 1<=left<=6:
        return 8
    e=now+timedelta(days=int(left))
    if key in SLOTS[0]:
        return 4
    for h in range(4,8):
        d=p.calendar[i+h].date()
        if key in SLOTS[1]:
            if d>=e:
                break
            if market_order(p,i+h,j)[-1]:
                return h
        elif d>=e and p.close[i+h,j,1]>=p.goal[i,j]:
            return h
    return 8


def execute(p,key,i,j,o,q,cost,cfg,limit):
    assert limit==(224 if key=='X' else 440)
    assert p.entries[key][i,j]+cfg.delay<=44
    return schedule(p,key,i,j)*54+8


def setup(p,keys):
    src,h=source(p)
    p.goal=src.reference
    p.n=block(p,evening(p)[2],5)
    pick=block(p,src.signal,8)
    def mask(value):
        return np.where(pick,value,np.nan)
    r=replace(src,signal=pick,accept=pick,anchor=np.full_like(src.anchor,440),
              shock=mask(src.shock),reference=mask(src.reference),scale=mask(src.scale))
    rules=install(p,r,dict.fromkeys(keys.replace('X',''),h))
    if 'X' in keys:
        previous=p.entries
        rules.update(install(p,src,dict(X=h)))
        previous.update(p.entries)
        p.entries=previous
    p.execute=execute
    p.extra_fields.extend([('release','i4'),('nday','i4'),('at_buy','i4'),('at_renewal','i4'),
                           ('effective_date','i4'),('short_sell','i2'),('screen_value','f8')])
    return rules


def trade(p,rules,cfg,groups):
    b=mixed(p,rules,cfg,groups)
    for k,x in b.items():
        x['release']=x['day']+(4 if k=='X' else 8)
        x['nday']=-1
        lag=int(k in 'LMN')
        for r in x:
            i,j=p.first+int(r['day']),r['j']
            r['at_buy']=p.reg[lag][i,0]
            if k=='X' or not r['q']:
                continue
            t=later(p.n,i,j)
            if t>=0:
                r['nday']=t-p.first
                continue
            code,_,_,left,_=p.reg[lag][i+4]
            r['at_renewal']=code
            if code:
                r['effective_date']=p.calendar[i+4].date().toordinal()+int(left)
    return b


def opportunity(p,r,x,z):
    d,j=int(r['day']),int(r['j'])
    i=d+p.first
    def mark(day,h):
        return datetime.combine(p.days[day].date(),time.min,tzinfo=CLOCK)+timedelta(minutes=int(GRID[h]))
    early=8+int(np.flatnonzero(p.present[i+4,j,8:53])[0])
    now=mark(d+4,2)
    micro=timedelta(microseconds=1)
    assert r['sell']//54==8 and r['q']>0
    sale=mark(d+8,int(r['sell'])%54)
    a,fee=charge(int(r['q']),price(p.open[i+4,j,early],-2))
    t,fee_t=charge(int(r['q']),price(r['x'],-2))
    delta=10000.*int(t-fee_t-a+fee)/int(r['debit'])
    r['short_sell'],r['screen_value']=early,delta
    return Opportunity(NAMES[j],x,z,now,mark(d+4,0)-timedelta(minutes=int(GRID[0])),
                       now,now+micro,mark(d+4,early),sale,sale+timedelta(minutes=10),delta,0.,0.)


def features(p,i,j,h,o,src,lag):
    t=i+4
    d=p.calendar[t].date()
    mark=p.close[t,j,1]
    goal=p.goal[i,j]
    m=log(p.market[t,1,3]/p.market[i,h,0])
    code,a,r,left,_=p.reg[lag][t]
    state=(src.shock[i,j],src.scale[i,j],h,log(o/goal),log(mark/goal) if isfinite(mark) else 0.,
           log(mark/o) if isfinite(mark) else 0.,m if isfinite(m) else 0.,not isfinite(mark),not isfinite(m))
    cal=(*(d.weekday()==w for w in range(5)),d.day,d.month,(d-p.calendar[i].date()).days,
         1<=periodic(d)<=6,code>0 and p.reg[lag][i,0]==code,code>0)
    x=tuple(map(float,(*state,*market_order(p,t,j),*cal)))
    return x,tuple(map(float,(a+r>0,a,r,left,1<=left<=6)))


def prepare(p):
    control=setup(p,'T')
    book=trade(p,control,Scenario(),[('T',)])['T']
    rows={0:[],1:[]}
    for r in book:
        if not r['q'] or r['nday']>=0:
            continue
        i,j,h=p.first+int(r['day']),r['j'],int(r['buy'])
        for lag,out in rows.items():
            x,z=features(p,i,j,h,r['o'],control['T'],lag)
            out.append(opportunity(p,r,x,z))
    return book,rows

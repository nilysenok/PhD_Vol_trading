"""Observed C128 states. Input positions for ended dates come only from the registered REF."""
from bisect import bisect_left
import hashlib
import json
import math
import numpy as np
import pandas as pd
from c114_votes import EVENTS

AUDIT = ['ticker','bar','kind','detail']
PRIOR = ['ticker','den','value']
STEP = pd.Timedelta(minutes=10)


def detail(**kw):
    return json.dumps(kw,sort_keys=True,separators=(',',':'))


def previous(tables):
    rows = []
    actual = tables['dni'].set_index(['ticker','den']).net
    for ticker,b in tables['positions'].groupby('ticker',sort=True):
        times = pd.DatetimeIndex(b.vremya).normalize()
        x = b.position.to_numpy(float)
        starts = np.r_[0,np.flatnonzero(times[1:]!=times[:-1])+1,len(x)]
        op,cl,dv = (b[k].to_numpy(float).tolist() for k in ('open','close','div'))
        for i,j in zip(starts[:-1],starts[1:]):
            if not i or not x[i-1] or times[i].year<2015:
                continue
            terms = []
            for h in range(i,j):
                p,y = float(x[h-1]),float(x[h])
                g = p*math.log(op[h]/cl[h-1])+(p*.87)*dv[h]
                terms.append((g+y*math.log(cl[h]/op[h]))-.0005*abs(y-p))
            net = math.fsum(terms)
            if not abs(net-actual.loc[ticker,times[i]])<=2e-12:
                raise ValueError('REF feature differs from daily money')
            rows.append((ticker,times[i],str(round(net*1e12))))
    return pd.DataFrame(rows,columns=PRIOR)


class SharedLoss:
    def __init__(self,prior):
        self.by = {}
        self.dates = {}
        for r in prior.itertuples():
            self.by.setdefault(r.ticker,{})[r.den] = int(r.value)

    def edge(self,a,b,d,name):
        left,right = self.by.get(a,{}),self.by.get(b,{})
        if (a,b) not in self.dates:
            self.dates[a,b] = sorted(left.keys()&right.keys())
        days = self.dates[a,b]
        i = bisect_left(days,d)
        day = days[i-1] if i else None
        l,r = left.get(day,0),right.get(day,0)
        winner = ''
        if max(l,r)<0 and l!=r:
            if name=='C128:NEUTRAL-S5':
                def key(t):
                    return hashlib.sha256(f'{d.date()}|{t}'.encode()).digest(),t
                winner = min((a,b),key=key)
            else:
                winner = a if (l>r)==(name=='C128:S5-2') else b
        return winner,detail(day=str(day.date()) if day else '',left=l,right=r,other=b,winner=winner)


class Tape:
    def __init__(self,n):
        self.n = n.reset_index(drop=True)
        self.index = pd.DatetimeIndex(n.vremya)
        self.c = n.close.to_numpy(float)
        self.w = n.Wstd.to_numpy(float)
        self.live = (n.source_ready&(n.volume>0)).to_numpy()
        self.bar = n.bar.to_numpy()
        self.lower = self.c<=self.w-n.A14.to_numpy(float)

    def observed(self,t):
        i = self.index.get_loc(t) if t in self.index else -1
        return self.c[i] if i>=0 and self.live[i] else None

    def before(self,t):
        first,second = self.observed(t-STEP),self.observed(t)
        return first is not None and second is not None and first>second

    def first(self,m):
        n = self.n
        mask = self.live&self.lower&(n.volume>=m*n.Vbar20)
        time = n.vremya
        minute = time.dt.hour*60+time.dt.minute
        mask &= (time==time.dt.floor('10min'))&minute.between(660,1019)
        for i in np.flatnonzero(mask):
            if (i and self.index[i-1]==self.index[i]-STEP and self.live[i-1] and not self.lower[i-1]):
                yield i


def decision(tapes,ticker,i,group,name,horizon,damage):
    b = tapes[ticker]
    if name=='C128:ALL-S6':
        return 'immediate',i
    if len(group)*2<=len(tapes)-1:
        return 'narrow',i
    if name=='C128:BROAD-S6':
        return 'immediate',i
    t = b.index[i]
    end = t.normalize()+pd.Timedelta(minutes=1060)
    for j in range(i+1,len(b.index)):
        u = b.index[j]
        if u+STEP>end:
            break
        if u!=u.floor('10min'):
            continue
        if b.c[j]>=b.w[j]:
            return 'cancel',j
        if b.live[j]:
            votes = 0
            for other in group:
                tape = tapes[other]
                c = tape.observed(u)
                votes += int(c is not None and c>tape.observed(t))
            if votes*2>len(group):
                return 'recovery',j
    expired = horizon>end or (horizon==end and (not damage or damage[1]))
    return ('expired' if expired else 'waiting'),-1


def observe(contexts,name,offset,horizon,damage=None):
    tapes = {t:Tape(c['standard']) for t,c in contexts.items()}
    audits,signals = [],[]
    for ticker,b in tapes.items():
        days,seen = contexts[ticker]['days'],set()
        for i in b.first(2+.5*offset):
            t = b.index[i]
            day = t.normalize()
            if day in seen or not (days.at[day,'A20']>0 and days.at[day,'Q0']>0):
                continue
            seen.add(day)
            group = sorted(k for k,tape in tapes.items() if k!=ticker and tape.before(t))
            kind,j = decision(tapes,ticker,i,group,name,horizon,damage)
            last = int(b.bar[j]) if j>=0 else -1
            audits.append((ticker,b.bar[i],'day',detail(group=group,last=last,status=kind)))
            if kind in ('immediate','recovery'):
                at = b.index[j]+STEP
                sid = f'C128|{ticker}|{at.isoformat()}|{name}|{offset}'
                signals.append((ticker,sid,'S6',last,b.index[j],at,day,True,days.at[day,'Q0'],b.w[i],'day'))
    return audits,pd.DataFrame(signals,columns=EVENTS)

"""Only earlier realized overnight costs enter the calendar decision."""
import calendar
import numpy as np
from .shorten import filter_orders,detail as summary,fall,PAIRS,GROUPS,VARIABLE,FILES,coverage
from .filters import misses
MATCH=False


def decisions(days,rf):
    a,b,c=np.zeros((3,len(days)),bool)
    dates=days.values.astype('datetime64[D]').astype(int)
    weekday=days.dayofweek.to_numpy()
    rate=np.round(rf[1:]*36500/np.diff(dates),8)
    for d,day in enumerate(days):
        past=np.flatnonzero(weekday[:max(0,d-1)]==weekday[d])[-5:]
        a[d]=len(past)==5 and (dates[past+1]-dates[past]>=3).sum()>=3
        b[d]=calendar.monthrange(day.year,day.month)[1]-day.day>4
        if d>=26:
            c[d]=np.median(rate[d-6:d-1])>np.median(rate[d-26:d-6])
    return a,b,c


def execute(p,key,i,j,o,q,paid,cfg,limit):
    return 62 if key in 'AC' and p.leave[key][i-p.first] else limit


def rules(p):
    a,b,c=decisions(p.days,p.rf)
    p.leave=dict(A=a,C=c)
    p.execute=execute
    take=fall(p,49,51)
    allow=np.zeros_like(take)
    allow[p.first:]=b[:,None]
    return filter_orders(p,take,dict(B=allow))


def timing(p,x):
    day=p.days.values.astype('datetime64[D]').astype(int)
    total=0
    cost=np.zeros(2)
    for r in x[x['q']>0]:
        d=int(r['day'])
        end=d+int(r['sell'])//54
        total+=int(day[end]-day[d])
        cost[int(d>=p.split)]+=p.rf[d+1:end+1].sum()*r['debit']/100
    net=np.array([x['net'][mask].sum()/100 for mask in (x['day']<p.split,x['day']>=p.split)])
    return dict(calendar=total,rate=cost,adjusted=net-cost)


def detail(p,b,arr,cfg):
    extra=summary(p,b,arr,cfg)
    for k in 'ABCU':
        extra[k].update(timing(p,b[k]))
    extra['B'].update(misses(p,b['B'],b['U']))
    return extra


def checks(k,s):
    t=s['base']['extra']
    z=t[k]
    return dict(funded=min(np.subtract(z['adjusted'],t['U']['adjusted']))>0,
                relative=min(z['comparison' if k=='B' else 'equal'])>0,
                pressure=max(z['gone'])<0 if k=='B' else min(z['clean'])>0)


def power(k,s):
    z=s['extra'][k]
    return coverage(s,'U') and min(z['paired'])>=20 and min(z['skip' if k=='B' else 'changes'])>=10

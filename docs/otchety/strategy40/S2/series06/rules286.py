"""Weekday decisions do not read future sessions."""
from dataclasses import replace
import numpy as np
from .rules267 import detail as history
from .rules282 import common,VARIABLE,PAIRS,GROUPS,FILES as OLD
FILES=(*OLD,'rules282.py')
MATCH=False


def leave(p,key,i,j,t):
    e=p.close[t,j,45]
    o=p.open[i,j,p.entries[key][i,j]-3]
    return (key=='A' and e<o) or (key=='C' and e>=o)


def early(p,key,i,j,o,q,cfg):
    p.quick=46
    return p.week[i]==4 and leave(p,key,i,j,i)


def execute(p,key,i,j,o,q,paid,cfg,limit):
    for h in range(4):
        if p.week[i+h]==4:
            if h and leave(p,key,i,j,i+h):
                return h*54+46
            break
    return limit


def rules(p):
    r=common(p)
    p.week=p.calendar.dayofweek.to_numpy()
    p.early,p.execute=early,execute
    keep=((p.week<1)|(p.week>4))[:,None]
    r['B']=replace(r['B'],accept=r['B'].signal&keep)
    return r


def detail(p,b,arr,cfg):
    extra=history(p,b,arr,cfg)
    ref=b['D']
    assert not ((b['A']['sell']!=ref['sell'])&(b['C']['sell']!=ref['sell'])).any()
    weekday=p.days.values.astype('datetime64[D]').astype(int)
    for k,x in b.items():
        valid=x['q']>0
        if k=='B':
            assert np.array_equal(x[valid],ref[valid])
        else:
            assert np.array_equal(x['q'],ref['q'])
        change=x['sell']!=ref['sell']
        time=long=0
        cost=np.zeros(2)
        for r in x[valid]:
            d=int(r['day'])
            t=d+r['sell']//54
            time+=weekday[t]-weekday[d]
            cost[int(d>=p.split)]+=p.rf[d+1:t+1].sum()*r['debit']/100
            long+=int(t<d+4 and weekday[t+1]-weekday[t]>=3)
        parts=(x['day']<p.split,x['day']>=p.split)
        money=np.array([x['net'][m].sum()/100 for m in parts])
        ok=~(x['over_in']|x['over_out'])
        extra[k].update(calendar=time,breaks=long,funded=money-cost,
                        changes=[(change&m).sum() for m in parts],
                        clear=[x['net'][ok&m].sum()/100 for m in parts])
    return extra


def checks(k,s):
    t=s['base']['extra']
    def better(field):
        return all(a>b for a,b in zip(t[k][field],t['D'][field]))
    return dict(pressure=better('clear'),funded=better('funded'),
                relative=min(t[k]['comparison' if k=='B' else 'equal'])>0)


def power(k,s):
    t=s['extra'][k]
    d=s['extra']['D']
    return min(t['changes'])>=10 and min(t['paired'])>=20 and min(d['indices'])>=20 and d['missing']<=.05*d['count']

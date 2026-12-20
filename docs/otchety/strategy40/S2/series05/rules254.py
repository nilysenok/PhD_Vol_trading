"""One fixed yearly choice, made from the preceding year's settled control."""
import numpy as np
from .rules245 import full,GROUPS,PAIRS,FILES as PRIOR
from .rules232 import lag,SECTOR,scale,normalized,MATCH,FILES as MORE
from .rules224 import past_window

FILES=(*PRIOR,*MORE,'rules245.py','rules232.py')


def choose(p,k,d,j,history):
    y=p.years[d]
    if k=='D' or y==2015:
        return 1.
    h=history[p.years[history['day']+history['sell']//54]==y-1]
    if k=='C':
        group=h[SECTOR[h['j']]==SECTOR[j]]
        bad=(group['over_in']|group['over_out']).sum()
        return float(len(group)<3 or bad*2<len(group))
    if k=='B':
        h=h[h['j']%2!=j%2]
    strong=p.high_group[h['day'],h['j']]
    if min(strong.sum(),(~strong).sum())<3:
        return 1.
    success=h['x']>=p.reference[h['day'],h['j']]
    a,b=success[strong].mean(),success[~strong].mean()
    return float(a==b or (a>b)==p.high_group[d,j])


def rules(p):
    d=full(p)
    w=past_window(p.close[:,:,45],50)
    above=w[:,:,-1]>w.mean(2)+2*w.std(2,ddof=1)
    p.high_group=lag(above)[p.first:]==1
    p.reference=p.close[p.first-2:-2,:,45]
    p.years=p.days.year.values
    p.extra_fields=[('effective','f8')]
    p.training=True
    p.adjust=choose
    return dict.fromkeys('ABCD',d)


def detail(p,b,arr,cfg):
    extra={}
    d=b['D']
    for k in 'ABC':
        x=b[k]
        yes=x['q']>0
        assert np.array_equal(x[yes],d[yes])
        omitted=(d['q']>0)&~yes
        delta=(arr[k]['net']-arr['D']['net'])[p.years>=2017].sum(0)
        extra[k]=dict(comparison=normalized(scale(p,x),scale(p,d)),
                      excluded=[(omitted&v).sum() for v in (x['day']<p.split,x['day']>=p.split)],
                      skipped=[(omitted&(p.years[x['day']]==z)).sum() for z in range(2015,2022)],
                      after=(delta.sum()-delta.max())/100)
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,after=t['after']>0)


def power(k,s):
    return min(s['extra'][k]['excluded'])>=10

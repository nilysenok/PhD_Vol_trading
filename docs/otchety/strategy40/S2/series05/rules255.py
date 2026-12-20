"""Only earlier completed control orders establish historical capacity."""
import numpy as np
from k12dev import cap,M
from .rules254 import full,GROUPS,PAIRS,MATCH,scale,normalized,FILES as PRIOR

FILES=(*PRIOR,'rules254.py')


def choose(p,k,d,j,history):
    old=history[history['j']==j][-3:]
    if k=='B' and len(old) and old['over_out'][-1]:
        return .5
    if k=='A':
        limit=np.inf
        hit=old[old['over_in']|old['over_out']]
        if len(hit):
            r=hit[-1]
            cfg=p.scenario
            limit=min(1.e9/(M*cfg.participation),cap(p,int(r['buy']),cfg.upper)[r['day']+p.first,j])
        p.bound[d,j]=limit
    return 1.


def limit(p,k,i,j,cfg,normal):
    if k=='A':
        return np.minimum(normal,p.bound[i-p.first,j])
    if k=='C':
        sl=slice(i-40,i)
        valid=p.present[sl,j,8]&p.present[sl,j,53]
        x=(p.high if cfg.upper else p.low)[sl,j,8]*p.volume[sl,j,8]
        return np.minimum(normal,x[valid][-20:].min()) if valid.sum()>=20 else np.nan
    return normal


def rules(p):
    p.extra_fields=[('effective','f8')]
    p.training=True
    p.bound={}
    p.adjust=choose
    p.ceiling=limit
    return dict.fromkeys('ABCD',full(p))


def detail(p,b,arr,cfg):
    extra={}
    d=b['D']
    for k,x in b.items():
        assert (x['q']<=d['q']).all()
        changed=x['q']!=d['q']
        extra[k]=dict(comparison=normalized(scale(p,x),scale(p,d)),
                      changed=[(v&changed).sum() for v in (x['day']<p.split,x['day']>=p.split)],
                      spent=x['debit'].sum()/100,missed=d['net'][x['q']==0].sum()/100,
                      bps=1.e4*x['net'].sum()/max(1,x['debit'].sum()))
    return extra


def checks(k,s):
    def less(v):
        def over(x):
            return v[x]['over_buy']+v[x]['over_sell']
        return over(k)<over('D')
    a,b,c=[s[h]['arms'] for h in ('base','m50','m100')]
    return dict(scaled=min(s['base']['extra'][k]['comparison'])>0,
                pressure=all(map(less,(a,b,c))),size=all(t[k]['net']>t['D']['net'] for t in (b,c)))


def power(k,s):
    return min(s['extra'][k]['changed'])>=10

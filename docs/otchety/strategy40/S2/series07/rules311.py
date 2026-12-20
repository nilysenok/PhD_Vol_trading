"""One night. Identify the next morning, the first hour and the rest of the session."""
import numpy as np
from .orders import source,install,coverage,FILES,VARIABLE

GROUPS=[tuple('ABCDU')]
PAIRS=[(k,'U',0.) for k in 'ABC']


def execute(p,key,i,j,o,q,paid,cfg,limit):
    return dict(A=56,B=62,C=100).get(key,limit)


def enter(p,handler,keys='ABCDU'):
    src,p.h=source(p)
    p.execute=handler
    return install(p,src,dict.fromkeys(keys,46))


def rules(p):
    return enter(p,execute)


def pairs(p,x,y):
    for name in ('day','j','buy','lot','limit','posted','guard','q','o','debit','status','over_in'):
        assert np.array_equal(x[name],y[name])
    diff=x['net']-y['net']
    change=x['sell']!=y['sell']
    assert np.array_equal(diff[~change],np.zeros_like(diff[~change]))
    clean=(x['q']>0)&~(x['over_in']|x['over_out']|y['over_out'])
    masks=x['day']<p.split,x['day']>=p.split
    return dict(changes=[(change&m).sum() for m in masks],clean=[diff[clean&m].sum()/100 for m in masks],
                clean_n=[(clean&change&m).sum() for m in masks],profit=[diff[m].sum()/100 for m in masks])


def details(p,b):
    extra={}
    for k,x in b.items():
        extra[k]=dict(refused=(x['status']=='guard').sum(),no_open=(x['status']=='no_open').sum(),
                      unposted=(x['status']=='filter').sum(),debit=x['debit'].sum()/100,
                      later=(x['sell']>x['due']).sum())
        if k!='D':
            extra[k].update(pairs(p,x,b['U']))
    return extra


def detail(p,b,arr,cfg):
    extra=details(p,b)
    for k,r in zip('BCU','ABC'):
        extra[k].update(step=pairs(p,b[k],b[r]))
    return extra


def checks(k,s):
    t=s['base']
    z=t['extra']
    def after(a):
        return t['arms'][a]['net']-z[a]['interest']
    return dict(pressure=min(z[k]['clean'])>0,saved=after(k)>after('U'))


def power(k,s):
    return coverage(s,'DU') and min(s['extra'][k]['changes'])>=10

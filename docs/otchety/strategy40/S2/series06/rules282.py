"""Matched quantities and a common reserve even after early sales."""
import numpy as np
from .rules267 import run,detail as history
from .rules268 import conditions,VARIABLE,PAIRS,GROUPS,SLOTS,FILES as OLD
FILES=(*OLD,'rules268.py')


def early(p,key,i,j,o,q,cfg):
    if key=='A':
        p.quick=int(p.entries[key][i,j])+6
    elif key=='B':
        p.quick=51
    return key in 'AB'


def execute(p,key,i,j,o,q,paid,cfg,limit):
    return 56 if key=='C' and np.isfinite(p.close[i+1,j,1]) else limit


def common(p):
    z,s,_,cases=conditions(p)
    return run(p,z,s,[cases[0]]*4)


def rules(p):
    p.early,p.execute=early,execute
    return common(p)


def detail(p,b,arr,cfg):
    extra=history(p,b,arr,cfg)
    ref=b['D']
    for k,x in b.items():
        for label in ('day','j','buy','lot','q','o','debit','limit'):
            assert np.array_equal(x[label],ref[label])
        active=x['q']>0
        assert np.all(x['early_due'][~active]==0) and np.all(x['sell'][~active]==-1)
        shift=active&(x['sell']!=ref['sell'])
        assert np.array_equal(x['net'][~shift],ref['net'][~shift])
        same=active&~(x['over_in']|x['over_out']|ref['over_in']|ref['over_out'])
        free=x['net']-ref['net']
        flows=[(x['net']-x['next_net']).sum(),*x['future_net'].sum(0)[:4]]
        assert sum(flows)==x['net'].sum()
        parts=(x['day']<p.split,x['day']>=p.split)
        extra[k].update(changes=[(shift&m).sum() for m in parts],flows=np.array(flows)/100,
                        no_pressure=[free[same&m].sum()/100 for m in parts],
                        fail=x['early_miss'].sum(),issued=(x['early_due']>0).sum(),
                        later=(active&(x['sell']>x['due'])).sum())
    return extra


def checks(k,s):
    return dict(pressure=min(s['base']['extra'][k]['no_pressure'])>0)


def power(k,s):
    d=s['extra']['D']
    return min(s['extra'][k]['changes'])>=10 and min(d['indices'])>=20 and d['missing']<=.05*d['count']

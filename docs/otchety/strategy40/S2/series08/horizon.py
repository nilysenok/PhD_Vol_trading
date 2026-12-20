"""One fixed maximum reserve. All decisions use only information at their own times."""
import numpy as np
from series07 import rules332 as old
from series07.rules332 import GROUPS,VARIABLE,PAIRS,trade,pairs,coverage,later
FILES=tuple('../series07/'+s if '/' not in s else s for s in old.FILES)


def setup(p,src,h,n,choose):
    r=old.setup(p,src,h,n)
    def execute(p,k,i,j,o,q,cost,cfg,limit):
        assert p.entries[k][i,j]+cfg.delay<=44
        if k in 'XT' or k=='U' and not getattr(choose,'conditional',False):
            return 440 if k=='U' else 224
        due=choose(p,k,i,j,later(p.n,i,j),o,q,cost,cfg)
        assert due<=limit
        return due
    p.execute=execute
    return r


def run(p,choose):
    src,h=old.source(p)
    return setup(p,src,h,old.block(p,old.evening(p)[2],5),choose)


def detail(p,b,arr,cfg):
    extra=old.detail(p,b,arr,cfg)
    for k in 'ABC':
        z=extra[k]
        z['frequent']=[v.sum()/100 for v in np.split(arr[k]['net']-arr['X']['net'],[p.split])]
        if k!='A':
            z['versus_a']=pairs(p,b[k],b['A'])
    return extra


def core(k,s):
    t=s['base']['extra']
    return dict(cash=min(np.subtract(t[k]['adjusted'],t['T']['adjusted']))>0,
                frequent=min(t[k]['frequent'])>0)


def power(k,s):
    return coverage(s,'TUX') and min(s['extra'][k]['changes'])>=10

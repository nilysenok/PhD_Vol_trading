"""One starting ruble per peer. The industry weight is a diagnostic only."""
import numpy as np
from series04.rules187 import SETS,SECTOR
from .rules224 import GROUPS,PAIRS,MATCH,leaders,past_window,build,detail as compare,scale,normalized,FILES as PRIOR

FILES=(*PRIOR,'rules224.py','../series04/rules187.py','../series04/rules186.py',
       '../series04/rules182.py','../rules81.py')


def prior(w,idx):
    valid=np.isfinite(w).all(2)&np.isfinite(idx).all(2)
    eligible=valid&(valid.sum(1,keepdims=True)>=13)
    r=w[:,:,-1]/w[:,:,0]
    q=idx[:,:,-1]/idx[:,:,0]
    b=np.zeros_like(valid)
    for g in SETS:
        weights=r[:,g]/r[:,g].sum(1,keepdims=True)
        a=np.argmax(weights,axis=1)
        ids=np.take(g,a)
        count=np.arange(len(w))
        b[count,ids]=eligible[:,g].all(1)&(r[count,ids]>1)&(weights[count,a]>1/len(g))
    return eligible&(r>q)&(r>1),b,eligible&(q<1)&(r>q),leaders(r,valid)&(r>1)


def rules(p):
    return build(p,prior(past_window(p.close[:,:,45],61),past_window(p.market[:,45,3,None],61)))


def detail(p,b,arr,cfg):
    extra=compare(p,b,arr,cfg)
    x,y=b['B'],b['D']
    same=y[SECTOR[y['j']]>=0]
    parts=[x['net'][SECTOR[x['j']]==k].sum()/100 for k in range(len(SETS))]
    extra['B'].update(groups=parts,sector=normalized(scale(p,x),scale(p,same)))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,sector=k!='B' or
                (min(t['sector'])>0 and sum(t['groups'])>max(t['groups'])))

"""First admission to four additional nights when no further N has been seen."""
from . import horizon
from .horizon import FILES,VARIABLE,GROUPS,PAIRS,trade,detail


def choose(p,k,i,j,t,o,q,cost,cfg):
    if t<0:
        return 440
    if k=='A':
        return 224
    f=p.close[t+1,j,1]
    if k=='B':
        return (t-i+5)*54+8 if f<p.close[t+1,j,0] else 224
    return 224 if f>=p.close[t,j,45] else (t-i+1)*54+8


def rules(p):
    return horizon.run(p,choose)


def checks(k,s):
    return dict(**horizon.core(k,s),other=k=='A' or min(s['base']['extra'][k]['versus_a']['profit'])>0)


def power(k,s):
    return horizon.power(k,s) and (k=='A' or min(s['extra'][k]['versus_a']['changes'])>=10)

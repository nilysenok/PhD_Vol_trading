"""Hour, evening, overnight and observed return to the prior range."""
import numpy as np
from .corridor import VARIABLE,coverage,choose,departure,install,regular,split,path,scale,normalized

GROUPS=[tuple('ABCT'),('W',)]
PAIRS=[(k,'T',0.) for k in 'ABC']


def exit_order(p,k,i,j,buy,hit,cfg):
    if k=='A':
        return buy+6-cfg.delay
    if k in 'TW':
        return 51
    return hit+1 if k=='C' and hit>=0 else 0


def rules(p):
    h=choose(p,dict(A=departure))['A']
    return install(p,dict(dict.fromkeys('ABCT',h),W=regular(p)),exit_order)


def detail(p,b,arr,cfg):
    z={}
    for k in 'ABC':
        t=z[k]=split(p,b[k],b['T'])
        t['ordinary']=normalized(scale(p,b[k]),scale(p,b['W']))
        t['cash']=[m.sum()/100 for m in np.split(arr[k]['net']-arr['W']['net'],[p.split])]
        if k in 'BC':
            t['path']=path(p,b[k],cfg)
    return z


def power(k,s):
    t=s['extra'][k]
    return (coverage(s,'TW') and min(t['changes'])>=10
            and (k!='C' or min(t['path'][:,0]-t['path'][:,5])>=10))


def checks(k,s):
    z=s['base']['extra'][k]
    return dict(regular=min(*z['ordinary'],*z['cash'])>0)

"""One initial debit, four successive sale-price differences."""
import numpy as np
from . import horizon
from .horizon import FILES,VARIABLE,GROUPS,PAIRS,trade,pairs,coverage


def choose(p,k,i,j,t,o,q,cost,cfg):
    if t>=0:
        return 224
    return dict(A=262,B=272,C=316)[k]


def rules(p):
    return horizon.run(p,choose)


def detail(p,b,arr,cfg):
    z=horizon.detail(p,b,arr,cfg)
    for k,r in zip('ABC','TAB'):
        z[k]['step']=pairs(p,b[k],b[r])
    c,u=b['C'],b['U']
    for name,mask in [('without',c['nday']<0),('observed',c['nday']>=0)]:
        z['U'][name]=pairs(p,u[mask],c[mask])
    for h in range(2):
        portions=sum(z[k]['step']['profit'][h] for k in 'ABC')+z['U']['without']['profit'][h]
        assert np.isclose(portions+z['U']['observed']['profit'][h],pairs(p,u,b['T'])['profit'][h])
    return z


def checks(k,s):
    step=s['base']['extra'][k]['step']
    return dict(**horizon.core(k,s),gain=min(step['profit'])>0,clean=min(step['clean'])>0)


def power(k,s):
    return horizon.power(k,s) and min(s['extra'][k]['step']['changes'])>=10

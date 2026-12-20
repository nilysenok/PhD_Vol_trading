"""Only after a decision on day four, observe a new N during the extension."""
from decimal import Decimal
import numpy as np
from book import cents
from . import horizon
from .horizon import FILES,VARIABLE,GROUPS,trade,coverage,later
PAIRS=[(k,'U',0.) for k in 'ABC']


def choose(p,k,i,j,t,o,q,cost,cfg):
    if t>=0:
        return 224
    if k=='U':
        return 440
    evening=later(p.n,i+4,j)
    if evening<0:
        return 440
    f=p.close[evening+1,j,1]
    e=p.close[evening,j,45]
    if k=='A' or k=='B' and f<e or k=='C' and f>=e:
        return (evening-i+1)*54+8
    return 440


choose.conditional=True


def rules(p):
    return horizon.run(p,choose)


def detail(p,b,arr,cfg):
    z=horizon.detail(p,b,arr,cfg)
    for k in 'ABCU':
        r=b[k]
        totals=np.zeros((4,3),np.int64)
        for x in r[(r['q']>0)&(r['nday']<0)]:
            i,j=p.first+x['day'],x['j']
            t=later(p.n,i+4,j)
            if t<0:
                continue
            initial=cents(Decimal(str(p.close[t,j,45]))*int(x['q']))-x['debit']
            totals[t-i-4]+=[1,initial,x['net']-initial]
        z[k].update(second=totals[:,0],before_second=totals[:,1]/100,after_second=totals[:,2]/100)
    return z


def checks(k,s):
    t=s['base']['extra']
    return dict(**horizon.core(k,s),continuation=min(np.subtract(t[k]['adjusted'],t['U']['adjusted']))>0)


def power(k,s):
    return coverage(s,'TUX') and min(s['extra'][k]['long']['changes'])>=10

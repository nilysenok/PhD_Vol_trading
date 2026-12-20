"""One retry with an unchanged yesterday price, no market fallback."""
from dataclasses import replace
from .rules98 import rules as prior
from .auction import GROUPS,PAIRS
FILES=('auction.py','rules98.py')


def rules(p):
    d=replace(prior(p)['A'],end=10)
    return dict(A=replace(d,exit='once'),B=replace(d,exit='kept'),
                C=replace(d,exit='refill'),D=d)


def detail2(p,b,arr,cfg):
    info={}
    for k in 'ABC':
        rows=b[k]
        yes=rows['route']=='limit2'
        missed=rows['q']==0
        info[k]=dict(count=[w.sum() for w in (yes&(rows['day']<p.split),yes&(rows['day']>=p.split))],
                     repeat=[rows['net'][w].sum()/100 for w in
                             (yes&(rows['day']<p.split),yes&(rows['day']>=p.split))],
                     missed=b['D']['net'][missed].sum()/100)
    return info

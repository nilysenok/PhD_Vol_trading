"""Only the first new adverse opening may trigger an order."""
import numpy as np
from dataclasses import replace
from .rules246 import GROUPS,PAIRS,full,detail as summary,checks as cash,power as size,settle,FILES as PRIOR
from .rules232 import SETS,SECTOR,FILES as SECTOR_FILES

FILES=(*PRIOR,*SECTOR_FILES,'rules232.py','rules246.py')


def recovery(p,i,j,h,prev):
    f=p.close[i+h,:,1]
    if SECTOR[j]<0:
        return f[j]>=prev,False
    g=[t for t in SETS[SECTOR[j]] if t!=j]
    moves=f/p.close[i-2,:,45]
    return f[j]>=prev,moves[j]>=moves[g].mean()


def rules(p):
    d=full(p)
    due={k:d.anchor.copy() for k in 'ABC'}
    for i,j in zip(*np.where(d.signal)):
        for h in range(1,4):
            prev=p.close[i+h-1,j,p.present[i+h-1,j]][-1]
            if p.close[i+h,j,0]<prev:
                b,c=recovery(p,i,j,h,prev)
                due['A'][i,j]=54*h+1
                for k,keep in zip('BC',(b,c)):
                    if not keep:
                        due[k][i,j]=54*h+2
                break
    p.dates=dict(D=d,**{k:replace(d,anchor=a) for k,a in due.items()})
    p.execute=settle
    return p.dates


def detail(p,b,arr,cfg):
    extra=summary(p,b,arr,cfg)
    a=b['A']
    m,n=a['day']+p.first,a['j']
    weak=(a['q']>0)&(p.dates['A'].anchor[m,n]<224)
    for k in 'ABC':
        stay=weak&(p.dates[k].anchor[m,n]==224)
        halves=[stay&v for v in (a['day']<p.split,a['day']>=p.split)]
        extra[k].update(stayed=[v.sum() for v in halves],optional=weak.sum(),
                        ungrouped=(weak&(SECTOR[n]<0)).sum(),
                        restored=[(b[k]['net']-a['net'])[v].sum()/100 for v in halves])
    return extra


def checks(k,s):
    return dict(**cash(k,s),kept=k=='A' or min(s['base']['extra'][k]['restored'])>0)


def power(k,s):
    return size(k,s) and (k=='A' or min(s['extra'][k]['stayed'])>=10)

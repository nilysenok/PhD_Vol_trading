"""On the second purchase require observable support outside the declining name."""
import numpy as np
from series04.rules187 import SETS
from .rules261 import (start,paused,detail as history,checks as required,power as enough,
                       MATCH,PAIRS,GROUPS,FILES as OLD)

FILES=(*OLD,'rules261.py','../series04/rules187.py','../series04/rules186.py',
       '../series04/rules182.py','../rules81.py','../series04/verify_path.py')


def peers(j):
    return next(([u for u in g if u!=j] for g in SETS if j in g),[])


def support(p,k,i,j,r):
    f,o=p.close[r,:,1],p.open[r,:,1]
    if k=='A':
        return p.market[r,1,3]>p.market[r,1,0] and f[j]<o[j]
    if k=='B':
        valid=np.isfinite(f+o)
        valid[j]=False
        return valid.sum()>=12 and 2*(f[valid]>o[valid]).sum()>valid.sum()
    if k=='C':
        names=peers(j)
        return bool(names) and np.all(f[names]>=p.close[i,names,45])
    return True


def rules(p):
    n,stop,down=start(p)
    out={'T':n}
    for k in 'ABCD':
        out[k]=paused(n,stop,lambda i,j,r:down[r,j] and support(p,k,i,j,r))
    return out


def detail(p,b,arr,cfg):
    extra=history(p,b,arr,cfg)
    for k in 'ABCD':
        count=np.zeros(2,int)
        net=np.zeros(2)
        for v in b[k][b[k]['q']>0]:
            i,j=v['day']+p.first,v['j']
            if p.initial[i,j]:
                continue
            h,t=divmod(int(v['sell']),54)
            if k=='C':
                names=peers(j)
                move=np.mean(p.open[i+h,names,t]/p.open[i,names,v['buy']]-1)
            else:
                move=p.market[i+h,t,0]/p.market[i,v['buy'],0]-1
            if np.isfinite(move):
                part=int(v['day']>=p.split)
                count[part]+=1
                net[part]+=(v['net']-v['debit']*move)/100
        extra[k].update(observed=count,residual=net)
    return extra


def checks(k,s):
    return dict(**required(k,s),other=min(s['base']['extra'][k]['residual'])>0)


def power(k,s):
    return enough(k,s) and min(s['extra'][k]['observed'])>=10

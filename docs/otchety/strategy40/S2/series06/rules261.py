"""Only closed marks observed before the first sale can determine the pause."""
import numpy as np
from series04.rules181 import lag
from .rules260 import (paused,source,broad,high,MATCH,GROUPS,PAIRS,power,checks,
                       detail as prior,FILES as OLD)
FILES=(*OLD,'rules260.py')


def start(p):
    n,stop,down,_=source(p)
    p.group=broad(p)['A'].accept|high(p)['B'].accept
    return n,stop,down


def flags(y,index):
    relative=y/index
    return y>=lag(y),relative>=lag(relative),y>=lag(y,2)


def rules(p):
    n,stop,down=start(p)
    out={'T':n}
    masks=flags(p.close[:,:,45],p.market[:,45,3,None])
    for k,m in zip('ABCD',(*masks,stop)):
        out[k]=paused(n,m,lambda i,j,r:down[r,j])
    return out


def detail(p,b,arr,cfg):
    extra=prior(p,b,arr,cfg)
    for k,t in extra.items():
        v=b[k]
        yes=p.initial[v['day']+p.first,v['j']]
        t['early']=((v['q']>0)&yes&(v['sell']//54==1)).sum()
    return extra

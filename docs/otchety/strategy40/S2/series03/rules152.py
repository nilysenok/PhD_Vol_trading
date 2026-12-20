"""Age of an underpricing episode seen before the first night."""
from dataclasses import replace
import numpy as np
from series02.daily import lag
from .night import events,starts,order
from .rules139 import GROUPS,PAIRS,detail2,power,checks
FILES=('rules139.py',)


def phases(v,fall):
    windows=np.lib.stride_tricks.sliding_window_view(v[:-1],50,axis=0)
    m=np.full_like(v,np.nan)
    s=m.copy()
    m[50:]=windows.mean(2)
    s[50:]=windows.std(2,ddof=1)
    r=v-lag(v)
    low=v<m-2.5*s
    valid=np.isfinite(v)&(s>0)
    eligible=low&valid&(lag(valid)==1)
    repeat=eligible&(lag(low)==1)
    return v-m,s,[eligible&~repeat,repeat&fall&(r<0),repeat&(r>0)&(lag(r)<=0)]


def rules(p):
    p.hold=np.ones_like(p.present[:,:,0])
    z,s,masks=phases(np.log(p.close[:,:,45]/p.market[:,45,3,None]),events(p)[0][2])
    result={}
    for (a,d),e in zip(GROUPS,masks):
        row=order(p,z,s,starts(p,e))
        result[a]=row
        shifted=lag(row.signal)==1
        result[d]=replace(row,entry=1,end=8,exit='target',signal=shifted,accept=shifted,
                          reference=lag(row.reference),anchor=lag(row.anchor),shock=lag(z),scale=lag(s))
    return result

"""Split the first morning decline by the last six bars and previous mark."""
from dataclasses import replace
import numpy as np
from .rules219 import filtered,compare
from .rules222 import morning,GROUPS,PAIRS,MATCH,checks,FILES as HISTORY

FILES=(*HISTORY,'rules222.py')


def masks(g,f,m,low):
    return (g>m)&(f>m),(g>m)&(f<=m),(g<m)&(f<low)


def rules(p):
    d=morning(p)
    g,f=p.close[:,:,0],p.close[:,:,1]
    m=np.roll(p.close[:,:,-1],1,0)
    low=np.roll(p.low[:,:,48:].min(2),1,0)
    e=d.signal&(g>f)&np.isfinite(low+m)
    return filtered(replace(d,signal=e,accept=e),masks(g,f,m,low))


def detail(p,b,arr,cfg):
    extra=compare(p,b,arr,cfg)
    v=b['D']
    count=sum(b[k]['q']>0 for k in 'ABC')
    assert (count<=1).all()
    other=v['net'][count==0].sum()
    assert sum(b[k]['net'].sum() for k in 'ABC')+other==v['net'].sum()
    for k in 'ABCD':
        x=b[k]
        i,j=x['day']+p.first,x['j']
        exposed=(x['q']>0)&(x['o']>=p.close[i-2,j,45])
        miss=(x['q']>0)&(p.close[i,j,1]>=p.close[i-1,j,-1])&np.isfinite(p.open[i,j,1])
        extra.setdefault(k,{}).update(rest=other/100,others=((count==0)&(v['q']>0)).sum(),
                            recovered=exposed.sum(),paid=x['net'][exposed].sum()/100,
                            excluded=miss.sum(),missnet=x['net'][miss].sum()/100)
    return extra

"""One decision to skip a second night, never extending the final date."""
import numpy as np
from .orders import source,coverage,FILES,VARIABLE
from .across import move,parts,compare,ordered,crosses

MATCH=False
GROUPS=[tuple('ABCDTUV')]
PAIRS=[(k,'V',0.) for k in 'ABC']


def decision(p,src,h):
    i,j=np.where(src.signal)
    e=p.close[i,j,45]
    y=p.close[i-1,j,45]
    g=p.close[i+1,j,0]
    f=p.close[i+1,j,1]
    bad=f<=g
    late=np.zeros_like(src.signal)
    late[i,j]=bad
    fell=np.zeros_like(src.signal)
    fell[i,j]=e<y
    b=np.zeros_like(src.signal)
    b[i,j]=np.isfinite(e+y)
    c=np.zeros_like(src.signal)
    c[i,j]=np.isfinite(g+f)
    c[i[bad],j[bad]]&=np.isfinite(p.close[i[bad]+2,j[bad],0])
    times=dict(A=h,B=2,C=2,D=h,T=h,U=46,V=2)
    return times,dict(A=1,B=1+fell,C=1+late,V=1),dict(B=b,C=c)


def rules(p):
    src,h=source(p)
    return move(p,src,*decision(p,src,h))


def detail(p,b,arr,cfg):
    extra=parts(p,b,arr,cfg,PAIRS)
    u,v,t=[ordered(b[k]) for k in 'UVT']
    for k in 'ABCV':
        x=ordered(b[k])
        shift=x['day']-x['trigger_day']
        extra[k].update(evening=compare(p,x,u,cfg),to_morning=crosses(p,x,v),to_first=crosses(p,x,t),
                        later=[(shift==2).sum(),((shift==2)&(x['q']>0)).sum()])
    return extra


def checks(k,s):
    t=s['base']
    z=t['extra'][k]
    def after(x):
        return t['arms'][x]['net']-t['extra'][x]['interest']
    return dict(other=min(z['evening']['equal'])>0,relative=min(z['equal'])>0,
                net=min(np.subtract(t['arms'][k]['halves'],t['arms']['U']['halves']))>0,
                saved=after(k)>max(after('V'),after('U')))


def power(k,s):
    z=s['extra'][k]
    return (coverage(s,'DTUV') and min(z['paired']+z['evening']['paired'])>=20
            and min(z['shifted']+z['evening']['shifted'])>=10)

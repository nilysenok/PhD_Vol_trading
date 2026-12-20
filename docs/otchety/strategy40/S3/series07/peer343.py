import numpy as np

LIVE = "ABCDEFGIJ"


from restart6 import act


def review(d,p,key,s,old,held,fills,why):
    p.raw=key
    group=next(k for k,values in zip('ABC',('ADG','BEI','CFJ')) if key in values)
    return act(d,p,group,s,old,held,fills,why,trigger,ready)


def trigger(d,p,kind,j,at,held,fills):
    t=p.day-1
    if t<252 or t<=at//9:
        return
    z=d['c'][t-252:t+1,j]
    if min(z)<=0 or not np.isfinite(z).all() or not all(d['fresh'][t-252:t+1,j]):
        return
    edges=[field[q,h,j] for q in (t-1,t)
           for field,h in ((d['hour_o'],0),(d['hour_c'],8))]
    if not np.isfinite(edges).all() or min(edges)<=0:
        return
    _,a,b,c=edges
    if not np.round(c,12)<np.round(b,12)<np.round(a,12):
        return
    logs=[int(x) for x in np.round(np.log(z[1:]/z[:-1])*10**12)]
    grows=sum(logs[:-63])>0
    if kind=='A':
        return t,grows
    if kind=='B':
        supported=min(sum(logs[-63:-42]),sum(logs[-42:-21]))>0
        local=np.round(z[-6],12)<np.round(z[-1],12)
        stay={'B':supported and local,'E':supported,'I':local}[p.raw]
        if stay:
            return
    else:
        depth=np.round(np.log([a/b,b/c])*10**12)
        falling=depth[0]<depth[1]
        cut={'C':not grows and falling,'F':not grows,'J':falling}[p.raw]
        if not cut:
            return
    return t


def ready(d,p,kind,j,at,mark):
    if kind in 'BC':
        return True
    t,up=mark
    if p.raw=='D':
        return up
    x=d['hour_o'][p.day-1,0,j]
    y=d['hour_c'][p.day-1,-1,j]
    if min(x,y)<=0 or not np.isfinite([x,y]).all():
        return False
    old=d['hour_c'][t,-1,j]
    return (up or p.raw=='G') and np.round(y,12)>np.round(x,12) and np.round(y,12)>np.round(old,12)

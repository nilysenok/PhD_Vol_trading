import numpy as np

LIVE = "ABCDEFGIJ"


def first(d,p,fills,j):
    t=9*p.day
    past=np.flatnonzero(fills[:,j]>0)
    if not len(past):
        return True
    when=past[-1]
    delay=d['entry_delay']
    source=[u for u in (when-delay-1,when-delay) if u>=0 and p.orders[u,j]>0
            and u+delay+int(u%9!=8)==when]
    assert len(source)==1
    k=d['hour_k'][:p.day,:,j].reshape(-1)
    assert len(k)==t and k[source[0]]
    return not k[source[0]:].all()


def decide(d,p,key,s,old,held,fills,trace):
    out=p.base.copy()
    i=p.day
    known,rate,vol=d['ru'][i]
    if not known or (key not in 'GJ' and rate>=0):
        return out
    close=d['c'][i-3:i].round(12)
    full=d['fresh'][i-3:i].all(0)&(np.isfinite(close)&(close>0)).all(0)
    if full.sum()<9:
        return out
    owned=held[-1]
    valid=out&full&p.active
    if key in 'ADG':
        if key=='A' and vol>=0:
            return out
        if np.round(np.median((close[-1,full]/close[-2,full]).round(12)),12)>=1:
            return out
        remove=valid&~owned
        for j in np.flatnonzero(remove):
            remove[j]=first(d,p,fills,j)
    elif key in 'BEI':
        opening=d['hour_o'][i-1,0].round(12)
        gap=(opening>0)&(opening<close[-2])
        keep=((key=='E')|(vol>0))&((key=='I')|(close[-1]>opening))
        remove=valid&~owned&gap&~np.asarray(keep,bool)
    else:
        if key=='C' and vol>=0:
            return out
        a,b=((close[1:]>close[:-1])&full).sum(1)
        if b>=a or 2*b>full.sum():
            return out
        remove=valid&owned
    trace[remove]=1
    out[remove]=False
    return out

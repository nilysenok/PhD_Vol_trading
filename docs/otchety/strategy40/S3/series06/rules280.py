import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


from rules271 import prices


def major(d,t,j,since,reverse):
    if since>t*9:
        return False
    o = d['hour_o'][t,:,j].round(12)
    c = prices(d,t,j,0)
    if not np.isfinite(c).all():
        return False
    wins = (c>o).sum()
    return (0<wins<5 and c[8]>o[0]) if reverse else (wins>=5 and c[8]<o[0])


def entry(d,p,key,j,buy,held,fills):
    t,a = divmod(buy,9)
    i = p.day-1
    price = d['hour_o'][t,a,j].round(12)
    c = d['c'][t:i+1,j].round(12)
    if not d['fresh'][i,j] or c[-1]<=price:
        return None
    if key=='C':
        return True if major(d,i,j,buy,False) else None
    if len(c)<3 or not d['fresh'][t:i+1,j].all():
        return None
    step = np.diff(np.r_[price,c])
    if key=='A':
        if (step[:-1]>0).all() and step[-1]<=0:
            return c[-2],0
    elif step[-1]<0:
        ix = np.flatnonzero(c>np.maximum.accumulate(np.r_[price,c[:-1]]))
        if len(ix)>1 and ix[-1]>ix[-2]+1 and (step[ix[-1]+1:-1]>=0).all():
            return c[ix[-1]],ix[-1]-ix[-2]


def recover(d,p,key,j,sale,level):
    if key=='C':
        return major(d,p.day-1,j,sale,True)
    h,lag = level
    if not d['fresh'][p.day-1,j]:
        return False
    if key=='A':
        return d['c'][p.day-1,j].round(12)>h
    rows = np.flatnonzero(d['fresh'][sale//9:p.day,j])
    values = d['c'][rows+sale//9,j].round(12)
    ix = rows[values>np.maximum.accumulate(np.r_[h,values[:-1]])]
    return (np.diff(ix)<=lag).any()

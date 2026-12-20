import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


def entry(d,p,key,j,buy,held,fills):
    i=p.day-1
    t,h=divmod(buy,9)
    if i<=t or not d['fresh'][i-1:i+1].all():
        return None
    if key=='B':
        base=d['hour_o'][t,h]
        if np.isfinite(base+d['hour_c'][t,h]).all() and (base>0).all():
            rel=d['c'][i-1:i+1]/base
            a,b=np.median(rel,axis=1).round(12)
            if a<=1<b and (rel[:,j].round(12)<1).all():
                return base
        return None
    if i<=t+1:
        return None
    fresh=d['fresh'][t:i+1].all(1)
    valid=fresh[:-1]&fresh[1:]
    rel=d['c'][t+1:i+1][valid]/d['c'][t:i][valid]
    if len(rel)<2:
        return None
    m=np.median(rel,axis=1).round(12)
    own=rel[:,j].round(12)
    if key=='A':
        if own[-1]<1<m[-1] and m[-1]>m[:-1].max():
            return True
    elif valid[-2] and own[-2]>m[-2] and own[-1]<m[-1] and m[-1]>1:
        past=d['c'][t:i-1,j][d['fresh'][t:i-1,j]]
        if len(past) and d['c'][i-1,j].round(12)>past.max().round(12):
            return True


def recover(d,p,key,j,sale,level):
    i=p.day-1
    if not d['fresh'][i].all():
        return False
    if key!='B' and not d['fresh'][i-1].all():
        return False
    rel=d['c'][i]/(level if key=='B' else d['c'][i-1])
    own,m=rel[j].round(12),np.median(rel).round(12)
    if key=='A':
        return own>m>1
    return min(own,m)>1 if key=='B' else m<1<own

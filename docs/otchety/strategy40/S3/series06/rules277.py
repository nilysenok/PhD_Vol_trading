import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


from rules271 import prices


def entry(d,p,key,j,buy,held,fills):
    t,a = divmod(buy,9)
    i = p.day-1
    if t>=i:
        return None
    o = d['hour_o'][t:i+1,0,j].round(12)
    o[0] = d['hour_o'][t,a,j].round(12)
    c = d['hour_c'][t:i+1,8,j].round(12)
    vo = np.isfinite(o)&(o>0)
    vc = np.isfinite(c)&(c>0)
    ok = vo[1:]&vc[1:]&vc[:-1]&(o[1:]>c[:-1])
    if not ok[-1]:
        return None
    if key=='A' and (prices(d,i,j,0)<o[-1]).all():
        return o[-1]
    if key=='B' and len(ok)>1 and ok[-2] and (c[-2:]<o[-2:]).all():
        return o[-1]
    if key=='C':
        high = c[:-1][vc[:-1]].max()
        if c[-1]<=high and o[-1]>o[:-1][vo[:-1]].max():
            return max(o[-1],high)


def recover(d,p,key,j,sale,level):
    t = p.day-1
    c = d['hour_c'][t,8,j].round(12)
    if not np.isfinite(c):
        return False
    if key!='B':
        return c>level
    o = d['hour_o'][t,0,j].round(12)
    past = d['hour_c'][t-1,8,j].round(12)
    return sale//9<t and c>o>past>0

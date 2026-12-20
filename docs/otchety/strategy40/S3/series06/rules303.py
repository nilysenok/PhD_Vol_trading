import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


from rules271 import prices


def entry(d,p,key,j,buy,held,fills):
    t,h=divmod(buy,9)
    i=p.day-1
    if not d['fresh'][i,j]:
        return None
    c=prices(d,i,j,h if i==t else 0)
    if key=='A':
        z=c[:8][np.isfinite(c[:8])]
        if len(z) and c[8]<d['hour_o'][i,8,j].round(12) and c[8]<z.min():
            top=d['c'][t:i+1,j][d['fresh'][t:i+1,j]].max()
            return d['hour_o'][t,h,j].round(12),top.round(12)
    elif i>t:
        if key=='B' and d['fresh'][t,j] and d['c'][i,j].round(12)<d['c'][t,j].round(12):
            return d['c'][i,j].round(12)
        if key=='C' and c[0]>d['hour_o'][i,0,j].round(12)>c[8]:
            return c[8],c[0]


def recover(d,p,key,j,sale,level):
    t,h=divmod(sale,9)
    i=p.day-1
    sold=d['hour_o'][t,h,j].round(12)
    valid=d['fresh'][i,j]
    last=d['c'][i,j].round(12)
    if key=='B':
        return sold>=level or (valid and i>t and d['fresh'][i-1,j] and last>d['c'][i-1,j].round(12))
    a,b=level
    if key=='C':
        return sold>a or (valid and last>=b)
    if not valid:
        return False
    return last>=b if np.log(sold/a).round(12)>.001 else np.log(last/a).round(12)>=.001

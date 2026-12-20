import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


def entry(d,p,key,j,buy,held,fills):
    t,a = divmod(buy,9)
    i = p.day-1
    if key=='C':
        if t==i:
            return None
        c = d['hour_c'][i-1:i+1,8,j].round(12)
        start = d['hour_o'][i,0,j].round(12)
        cost = d['hour_o'][t,a,j].round(12)
        if 0<start<c[1]<c[0]<cost:
            return cost
        return None
    v = np.where(d['fresh'][t:i+1,j],d['c'][t:i+1,j],np.nan).round(12)
    if len(v)<5:
        return None
    if key=='B':
        if v[-5]>v[-4]>v[-3]>v[-1] and v[-3]<v[-2]<v[-5]:
            return v[-2]
    else:
        loc = np.flatnonzero((v[:-2]<v[1:-1])&(v[1:-1]>v[2:]))+1
        if len(loc)==2 and loc[-1]==len(v)-2 and v[loc[1]]<v[loc[0]]:
            return v[loc[0]]


def recover(d,p,key,j,sale,level):
    if key!='C':
        return d['fresh'][p.day-1,j] and d['c'][p.day-1,j].round(12)>level
    o = d['hour_o'][sale//9+1:p.day,0,j].round(12)
    v = d['hour_c'][sale//9:p.day,8,j].round(12)
    return ((o>0)&(o<v[:-1])&(v[:-1]<v[1:])).sum()>=2

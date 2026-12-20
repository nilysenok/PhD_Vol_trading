import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


def source(d,lo,hi,j):
    t = np.arange(lo,hi*9)
    o = d['hour_o'][lo//9:hi,:,j].ravel()[lo%9:]
    c = d['hour_c'][lo//9:hi,:,j].ravel()[lo%9:]
    m = np.isfinite(o+c)&(o>0)&(c>0)
    return t[m],o[m],c[m]


def entry(d,p,key,j,buy,held,fills):
    t,o,c = source(d,buy,p.day,j)
    if len(c)<2:
        return None
    gain = np.log(c/o).round(12)
    total = np.log(c[-1]/o[0]).round(12)
    if key=='C':
        daily = c[np.r_[np.diff(t//9)>0,True]]
        changes = np.log(daily/np.r_[o[0],daily[:-1]]).round(12)
        if len(changes)>1 and total>0 and (changes>0).sum()==1 and (total-changes.max()).round(12)<0:
            return o[0],changes.max()
    else:
        pos = gain.argmax()
        if key=='A' and total>0 and (total-gain[pos]).round(12)<=0:
            return gain[pos],t[pos]//9
        if key=='B' and gain[pos]>0 and len(c)-pos>=3 and (gain[pos+1:]<0).all():
            return c[pos].round(12)


def recover(d,p,key,j,sale,level):
    t,o,c = source(d,max(sale,9*(p.day-1)),p.day,j)
    if not len(c):
        return False
    if key=='A':
        limit,day = level
        return p.day-1!=day and np.log(c/o).round(12).max()>=limit
    if key=='B':
        return c[-1].round(12)>=level
    price,step = level
    return (np.log(c[-1]/price).round(12)-step).round(12)>0

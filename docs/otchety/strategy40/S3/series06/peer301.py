import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


from decimal import Decimal


def dec(a):
    return Decimal(str(np.round(a,12)))


def trigger(d,p,kind,j,at,held,fills):
    start=at//9
    first=dec(d['hour_o'].reshape(-1,17)[at,j])
    before=first
    moves=[]
    levels=[]
    for i in range(start,p.day):
        if not d['fresh'][i,j]:
            return None
        cp=dec(d['c'][i,j])
        moves.append(cp-before)
        levels.append(cp)
        before=cp
    if len(moves)<2:
        return None
    if kind=='A':
        if moves[-2]>0 and moves[-1]+moves[-2]<=0 and moves.index(min(moves))==len(moves)-1:
            return Decimal(0)
    elif kind=='B':
        top=max(levels)
        if levels[0]>first and top+first>levels[-1]+levels[0]:
            return (top+levels[-1])/2
    elif moves[-1]<0 and moves[-2]<0 and max(moves)>0:
        fall=abs(moves[-1])+abs(moves[-2])
        if fall>max(moves):
            return fall


def ready(d,p,kind,j,at,mark):
    if not d['fresh'][p.day-1,j]:
        return False
    if kind!='B':
        mark+=dec(d['hour_o'].reshape(-1,17)[at,j])
    return dec(d['c'][p.day-1,j])>mark

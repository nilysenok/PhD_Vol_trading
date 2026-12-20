import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


from rules271 import prices

BUDGET = .001


def entry(d,p,key,j,buy,held,fills):
    t,a = divmod(buy,9)
    i = p.day-1
    if not d['fresh'][i,j] or t==i:
        return None
    price = d['hour_o'][t,a,j]
    past = d['c'][t:i,j][d['fresh'][t:i,j]]
    if not len(past):
        return None
    v = np.log(past/price).round(12)
    last = np.log(d['c'][i,j]/price).round(12)
    high = v.max()
    if key=='A':
        trigger = high>BUDGET and 0<=last<=BUDGET
    elif key=='B':
        trigger = v[-1]>BUDGET>=last
    else:
        trigger = high>BUDGET and 0<(last-high).round(12)<BUDGET
    if trigger:
        return price,last


def recover(d,p,key,j,sale,level):
    price,h = level
    t = p.day-1
    if key=='B':
        return sale<=9*t and (np.log(prices(d,t,j,0)/price).round(12)>BUDGET).all()
    if not d['fresh'][t,j]:
        return False
    x = np.log(d['c'][t,j]/price).round(12)
    u = np.log(d['hour_o'][sale//9,sale%9,j]/price).round(12)
    lim = max(2*BUDGET,u+BUDGET) if key=='A' else h+BUDGET+max(h-u,0)
    return x>np.round(lim,12)

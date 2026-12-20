import numpy as np
from daily3 import take

LIVE = 'ABCDEF'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    def memo(name,kind=int):
        return s.setdefault(name,np.zeros(len(old),kind))
    cause = memo('pending')
    paid,real = memo('in',float),memo('out',float)
    last = memo('reason')
    chance = memo('first')
    alive = memo('no_break',bool)
    gone = (cause==0)&held[-10].astype(bool)&~p.prev
    cause[gone] = 1
    alive[gone] = True
    for u in range(9):
        buy = fills[u-9]>0
        sold = fills[u-9]<0
        price = np.round(d['hour_o'][i-1,u],12)
        last[buy] = cause[buy] = chance[buy] = 0
        paid[buy] = price[buy]
        assert (cause[sold]>0).all()
        real[sold] = price[sold]
        last[sold] = cause[sold]
        chance[sold] = 1
        cause[sold] = 0
        on = d['hour_k'][i-1,u]
        alive &= on
        cause[(cause==0)&held[u-9].astype(bool)&~on] = 2
    chance[(chance==2)&~p.base] = 0
    chance[(chance==1)&p.base] = 2
    c = d['c'][i-1].round(12)
    fresh = d['fresh'][i-1]
    if key in 'AD':
        reject = ((last==1)|(key=='D'))&~(fresh&(c>real))
    elif key in 'BE':
        reject = ((last==2)|(key=='E'))&~(fresh&(c>=paid))
    else:
        reject = (chance==2)&(((last==1)&alive)|(key=='F'))
    ask = p.base&(last!=0)
    trace[ask] = last[ask]
    trace[ask&reject] += 2
    team = p.base&~(ask&reject)
    return team if p.meeting or (team!=old).any() else None

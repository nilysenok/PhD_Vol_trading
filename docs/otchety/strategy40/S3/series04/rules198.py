import numpy as np
from daily3 import take

LIVE = 'ABCDEF'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    def field(name,kind=int):
        return s.setdefault(name,np.zeros(len(old),kind))
    cause = field('pending')
    start,exit_at,drop = [field(k) for k in ('start','exit','drop')]
    last,first = [field(k) for k in ('last','first')]
    off,continuous,renew,later = [field(k,bool) for k in ('off','continuous','renew','later')]
    high = field('top',float)
    gone = (cause==0)&held[-10].astype(bool)&~p.prev
    cause[gone],drop[gone],continuous[gone],off[gone] = 1,i-1,True,False
    on = d['hour_k'][i-1]
    ok = np.isfinite(d['hour_o'][i-1])
    drop[p.prev]=0
    off |= (~on&ok).all(0)&~p.prev&(drop>0)
    for u in range(9):
        t = 9*(i-1)+u
        buy,sell = fills[u-9]>0,fills[u-9]<0
        start[buy] = t
        last[buy] = cause[buy] = first[buy] = drop[buy] = 0
        assert (cause[sell]>0).all()
        exit_at[sell] = t
        last[sell] = cause[sell]
        first[sell],cause[sell] = 1,0
        renew[sell] = later[sell] = False
        for j in np.flatnonzero(sell):
            v=d['hour_c'][:i,:,j].ravel()[start[j]:t]
            high[j]=np.round(np.nanmax(v),12)
        continuous &= on[u]
        before = on[u-1] if u else d['hour_k'][i-2,8]
        activation = ~before&on[u]&ok[u]
        renew |= activation
        later |= activation&(exit_at<9*(i-1))
        cause[(cause==0)&held[u-9].astype(bool)&~on[u]]=2
    first[(first==2)&~p.base]=0
    first[(first==1)&p.base]=2
    eligible=p.base&(first==2)&((last==1)|(key=='D'))
    c=d['hour_c'][i-1,8].round(12)
    admit={'A':off,'B':continuous&(c>high),'C':later,'D':renew,'E':np.zeros_like(old),'F':renew}
    denied=eligible&~admit[key]
    trace[eligible]=last[eligible]
    trace[denied]+=2
    team=p.base&~denied
    return team if p.meeting or (team!=old).any() else None

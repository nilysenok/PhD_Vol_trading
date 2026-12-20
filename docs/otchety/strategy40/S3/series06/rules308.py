import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    p.raw=key
    meetings=s.setdefault('calendar',[])
    if p.init or p.meeting:
        meetings.append(p.day)
    p.meetings=meetings
    s=s.setdefault('breaks',{})
    policy='ABCABCDEF'['ABCDEFGIJ'.index(key)]
    return apply(d,p,policy,s,old,held,fills,trace,entry,recover)


from daily3 import frame


def entry(d,p,key,j,buy,held,fills):
    t,h=divmod(buy,9)
    i=p.day-1
    if i<=t or not d['fresh'][i-1:i+1,j].all():
        return
    a,b=d['c'][i-1:i+1,j].round(12)
    price=d['hour_o'][t,h,j].round(12)
    single=p.raw in 'DEF'
    if key=='A':
        if a>price>=b:
            q=frame(d,i)
            if single or (q.valid[j] and p.valid[j] and list(q.first).index(j)<list(p.first).index(j)):
                return d['c'][t:p.day,j][d['fresh'][t:p.day,j]].max().round(12)
    elif key=='B':
        group=np.flatnonzero(p.base)
        if len(group)==3 and d['fresh'][i-1:i+1,group].all() and d['passed'][i-1,j] and not p.passed[j]:
            u=group[group!=j]
            if single or (b<a and (d['c'][i,u].round(12)>d['c'][i-1,u].round(12)).all()):
                return u
    else:
        at=max(u for u in p.meetings if u<=t)-1
        if d['fresh'][at,j] and b<d['c'][at,j].round(12)<=a:
            moves=np.diff(d['k'][t:p.day].sum(1))
            if single or (moves[-1]<0 and (moves[:-1]>=0).all()):
                return price


def recover(d,p,key,j,sale,level):
    i=p.day-1
    if not d['fresh'][i,j]:
        return False
    last=d['c'][i,j].round(12)
    if key=='A':
        return last>level
    if key=='B':
        q=np.r_[j,level]
        if not d['fresh'][i-1:i+1,q].all():
            return False
        x=(d['c'][i,q].round(12)/d['c'][i-1,q].round(12)).round(12)
        return x[0]>x[1:].max()
    return np.log(last/level).round(12)>.001

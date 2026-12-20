import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    t=p.day-1
    covered,e,b,w,_,_=d['fomc'][p.day]
    active=bool(e or (b and key in 'AD'))
    if key in 'GIJ':
        active=not e and not b and w in ((1,2,3) if key=='G' else (2,3))
    for j in set(s)-p.base:
        del s[j]
    def price(at):
        v=np.round(d['hour_o'][divmod(at,9)][j],12)
        if np.isfinite(v) and v>0:
            return v
    def close(day):
        v=np.round(d['hour_c'][day,8,j],12)
        if np.isfinite(v) and v>0:
            return v
    for j in p.base:
        record=s.setdefault(j,dict(entries=[],sale=None,mark=None))
        paid=record['entries']
        if j in p.prev:
            for h in range(9*t,9*t+9):
                if fills[h,j]==1:
                    paid.append(h)
                if fills[h,j]==-1:
                    record['sale']=h
        last=close(t)
        owner=bool(held[-1,j])
        skip=False
        if record['mark'] is not None:
            skip=not last or last<record['mark']
            if not skip:
                record['mark']=None
        elif covered and active:
            if key in 'ADG':
                if not owner:
                    skip=not paid if key=='D' else paid and price(record['sale'])<price(paid[-1])
            elif key in 'BEI':
                prior=d['hour_k'][t-1,8,j]
                off=False
                for now in d['hour_k'][t,:,j]:
                    if prior and not now:
                        off=True
                    prior=now
                if off and j in p.prev and not owner and ((not paid) if key=='E' else paid):
                    mark=price(t*9 if key=='E' else paid[-1])
                    if mark is not None and (not last or last<mark):
                        record['mark']=mark
                        skip=True
            elif last and owner and (len(paid)==1 if key=='F' else len(paid)>=2):
                high=price(paid[-1])
                for day in range(paid[-1]//9,t):
                    high=max(high,close(day) or 0)
                skip=last<=high
        if skip:
            trace[j]=1
    return {j for j in p.base if not trace[j]}

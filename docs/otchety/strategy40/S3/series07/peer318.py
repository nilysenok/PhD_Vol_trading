import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    t=p.day
    allowed=set(p.base)
    active,meeting,next_day,weekday=d['schedule'][t]
    trigger={'A':meeting,'B':meeting,'C':next_day==1,
             'D':weekday==4 and not meeting,'E':weekday==4 and not meeting,
             'F':weekday==3 and next_day>=2,
             'G':next_day==7,'I':next_day==7,'J':next_day==8}
    if not active or not trigger[key]:
        return allowed
    rates={j:np.round(d['c'][t-1,j]/d['c'][t-2,j],12)
              for j in range(17) if d['fresh'][t-1,j] and d['fresh'][t-2,j]}
    for j in p.base:
        if key in 'ADG':
            drop=j not in p.prev and not held[-1,j]
        elif len(rates)<9:
            continue
        elif key in 'BEI':
            drop=not held[-1,j] and sum(x>1 for x in rates.values())>len(rates)//2
        else:
            drop=held[-1,j] and j in rates and rates[j]<min(1.,np.median(list(rates.values())))
        if drop:
            trace[j]=1
            allowed.remove(j)
    return allowed

import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    i=p.day-1
    valid,e,b,dow,num,first=d['fomc'][i]
    team=set(p.base)
    if key in 'ABC' and not first:
        return team
    if key in 'DEF' and (not valid or first or dow not in (3,4)):
        return team
    rows={}
    for j in range(17):
        prices=np.round([d['hour_c'][i-1,8,j],d['hour_o'][i,0,j],d['hour_c'][i,8,j]],12)
        if all(np.isfinite(prices)) and min(prices)>0:
            a,b,c=prices
            rows[j]=np.round([b/a,c/b,c/a],12)
    if len(rows)>=9:
        night,day,whole=np.median(list(rows.values()),axis=0)
        for j in p.base.intersection(rows):
            gap,out,daily=rows[j]
            if key in 'ADG':
                skip=not held[-1,j] and out<1<gap
            elif key in 'BEI':
                skip=held[-1,j] and daily<whole and whole>=1 and night<1
            else:
                skip=held[-1,j] and not (out>day or gap>=night)
            if skip:
                team.remove(j)
                trace[j]=1
    return team

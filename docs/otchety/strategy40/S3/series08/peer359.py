import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    team=set(p.base)
    i=p.day
    seen,left,right,middle=d['bond'][i]
    if not seen or key in ('A','B','C','J') and middle!=1:
        return team
    if key in ('D','E') and (left,right)!=(1,1):
        return team
    v={}
    for j in p.first:
        x=d['c'][i-3:i,j].round(12)
        if all(d['fresh'][i-3:i,j]) and min(x)>0 and all(np.isfinite(x)):
            v[j]=tuple(x)
    if len(v)<9:
        return team
    owned=set(np.where(held[-1])[0])
    common=team&set(v)
    free=common-owned
    rising={j for j,(a,b,c) in v.items() if c>b}
    if key in ('A','G','D'):
        if len(rising)>len(v)/2:
            return team
        remove=free&p.active
    elif key in ('B','I','E'):
        ratios=[np.round(c/b,12) for a,b,c in v.values()]
        if np.round(np.median(ratios),12)<=1:
            return team
        remove={j for j in common&owned&p.active if max(v[j][:2])>=v[j][2]}
    else:
        prior={j for j,(a,b,c) in v.items() if b>a}
        if len(rising)>=len(prior):
            return team
        possible=(p.passed&p.active&prior&rising)-owned-team
        incoming=[j for j in p.first[:3] if j in possible]
        if not free or not incoming:
            return team
        remove={min(free,key=lambda j:(p.x[j],j))}
        if key in ('C','F'):
            team.add(incoming[0])
            trace[incoming[0]]=2
    for j in remove:
        trace[j]=1
    return team-remove

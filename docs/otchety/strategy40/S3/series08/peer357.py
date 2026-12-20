import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    team=set(p.base)
    i=p.day
    seen,left,relative,right=d['bond'][i]
    if not seen:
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
    remove=set()
    if key in ('A','G','D'):
        if (key in ('A','D') and left!=1) or key=='A' and relative!=-1:
            return team
        names=(common&p.active)-owned-p.prev
        kept=set()
        for j in p.first:
            if j in names and v[j][2]!=v[j][1]:
                up=v[j][2]>v[j][1]
                if up in kept:
                    remove.add(j)
                kept.add(up)
    elif key in ('B','I','E'):
        ratios={j:np.round(c/b,12) for j,(a,b,c) in v.items()}
        median=np.round(np.median(list(ratios.values())),12)
        if left==1 or median>=1:
            return team
        for j in common&owned&p.active:
            if ratios[j]>=1:
                continue
            if (key!='E' and right!=-1) or (key!='I' and ratios[j]<=median):
                remove.add(j)
    else:
        if key in ('C','J') and relative!=-1:
            return team
        stale=[j for j in common-p.active if d['k'][i-2,j]]
        possible=(p.passed&p.active&set(p.first[:3])&set(v))-team-owned
        better=[j for j in possible if v[j][2]>max(v[j][:2])]
        if not stale or not better:
            return team
        remove={min(stale,key=lambda j:(p.x[j],j))}
        if key in ('C','F'):
            candidate=min(better,key=lambda j:(-p.x[j],j))
            team.add(candidate)
            trace[candidate]=2
    for j in remove:
        trace[j]=1
    return team-remove

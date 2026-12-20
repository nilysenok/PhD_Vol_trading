import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    team=set(p.base)
    i=p.day
    seen,left,relative,right=d['bond'][i]
    if not seen or key in ('A','B','C','J') and min(relative,right)!=1:
        return team
    if key in ('D','E') and left!=1:
        return team
    v={}
    for j in p.first:
        x=d['c'][i-3:i,j].round(12)
        prev=np.round(d['hh'][i-2,j],12)
        if all(d['fresh'][i-3:i,j]) and min(x)>0 and all(np.isfinite(x)) and np.isfinite(prev) and prev>0:
            v[j]=tuple(x)
    if len(v)<9:
        return team
    owned=set(np.where(held[-1])[0])
    free=(team&set(v))-owned
    if key in ('A','G','D'):
        ratios={j:np.round(c/b,12) for j,(a,b,c) in v.items()}
        median=np.round(np.median(list(ratios.values())),12)
        remove={j for j in free&p.active if ratios[j]<=median}
    elif key in ('B','I','E'):
        remove={j for j in owned&p.active&team&set(v)
                if 0<np.round(d['hour_o'][i-1,0,j],12)<=v[j][0]<v[j][1]}
    else:
        highs=[j for j in v if p.x[j]==1==np.round(d['hh'][i-2,j],12)]
        weak=[j for j in free if p.x[j]<1]
        possible=(p.passed&p.active&set(p.first[:3]))-team-owned
        if not weak or len(highs)!=1 or highs[0] not in possible:
            return team
        remove={min(weak,key=lambda j:(p.x[j],j))}
        if key in ('C','F'):
            team.add(highs[0])
            trace[highs[0]]=2
    for j in remove:
        trace[j]=1
    return team-remove

import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    team=set(p.base)
    i=p.day
    seen,left,right,idx=d['bond'][i]
    if not seen:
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
    common=team&set(v)
    free=common-owned
    if key in ('A','G','D'):
        if (key=='D' and right==-1) or key=='A' and (left,right)==(1,-1):
            return team
        remove={j for j in free&p.active if max(v[j][0],v[j][-1])<v[j][1]}
    elif key in ('B','I','E'):
        if key=='B' and (left,right)!=(1,1) or key=='E' and right!=1:
            return team
        old=set(np.flatnonzero(d['k'][i-2]))
        if not (common&old)-p.active:
            return team
        remove={j for j in (common&p.active)-old if v[j][2]>v[j][1]}
    else:
        if key in ('C','J') and (left,right)!=(-1,1):
            return team
        values={}
        assert 0<idx<i
        for j in range(17):
            y=d['c'][idx-1:idx+1,j].round(12)
            if all(d['fresh'][idx-1:idx+1,j]) and all(np.isfinite(y)) and min(y)>0:
                values[j]=np.round(y[1]/y[0],12)
        if len(values)<9:
            return team
        winner=min(values,key=lambda j:(-values[j],j))
        valid=(set(p.first[:3])&p.active&p.passed&set(v))-team-owned
        if winner not in valid or values[winner]<=1:
            return team
        ratios={j:np.round(v[j][2]/v[j][1],12) for j in free}
        weak=[j for j in free if ratios[j]<1]
        if not weak:
            return team
        remove={min(weak,key=lambda j:(ratios[j],j))}
        if key in ('C','F'):
            team.add(winner)
            trace[winner]=2
    for j in remove:
        trace[j]=1
    return team-remove

import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    team=set(p.base)
    i=p.day
    known,money,turnover=d['ru'][i]
    if not known:
        return team
    ratios={}
    for j in p.first:
        v=d['c'][i-3:i,j].round(12)
        x=d['hh'][i-3:i,j].round(12)
        if all(d['fresh'][i-3:i,j]) and min(v)>0 and min(x)>0 and all(np.isfinite(v)) and all(np.isfinite(x)):
            ratios[j]=np.round(v[2]/v[1],12)
    if len(ratios)<9:
        return team
    med=np.round(np.median(list(ratios.values())),12)
    owned=set(np.where(held[-1])[0])
    common=team&set(ratios)
    if key in ('A','G','D'):
        if (key in ('A','D') and money!=1) or (key in ('A','G') and turnover!=-1):
            return team
        losses=[j for j in common&owned&p.active if ratios[j]<1]
        if len(losses)<2:
            return team
        remove={min(losses,key=lambda j:(ratios[j],j))}
    elif key in ('B','I','E'):
        if money!=1:
            return team
        pause={'B':turnover==1 and med>=1,'I':turnover==1,'E':med>=1}
        remove=set() if pause[key] else (common&p.active)-p.prev-owned
    else:
        if key in ('C','J') and turnover!=-1:
            return team
        old_best={min(ratios,key=lambda j:(-np.round(d['hh'][k,j],12),j)) for k in (i-3,i-2)}
        good=(old_best&p.active&p.passed)-owned-team
        incoming=[j for j in p.first[:3] if j in good and ratios[j]>med]
        lagging=[j for j in common-owned if ratios[j]<med]
        if not lagging or not incoming:
            return team
        remove={min(lagging,key=lambda j:(ratios[j],j))}
        if key in ('C','F'):
            team.add(incoming[0])
            trace[incoming[0]]=2
    for j in remove:
        trace[j]=1
    return team-remove

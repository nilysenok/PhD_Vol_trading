import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    team=set(p.base)
    i=p.day
    known,left,right=d['ru'][i]
    if not known:
        return team
    prices={}
    for j in p.first:
        v=d['c'][i-4:i,j].round(12)
        x=d['hh'][i-3:i,j].round(12)
        if all(d['fresh'][i-4:i,j]) and min(v)>0 and min(x)>0 and all(np.isfinite(v)) and all(np.isfinite(x)):
            prices[j]=tuple(v)
    if len(prices)<9:
        return team
    owned=set(np.where(held[-1])[0])
    common=team&p.active&set(prices)
    order=[sorted(prices,key=lambda j:(-np.round(d['hh'][k,j],12),j)) for k in range(i-3,i)]
    if key in ('A','G','D'):
        if key=='A' and left!=1 or key!='G' and right!=-1:
            return team
        remove={j for j in common-owned if min(order[1].index(j),order[2].index(j))>order[0].index(j)}
    elif key in ('B','I','E'):
        if key!='E' and (left,right)!=(1,-1):
            return team
        ratios=[np.round(t[-1]/t[-2],12) for t in prices.values()]
        end=[j for j in team-p.active if j in prices and d['k'][i-2,j]]
        j=order[-1][0]
        if not end or np.round(np.median(ratios),12)>=1 or j==order[1][0]:
            return team
        if j not in set(p.first[:3])&p.active&p.passed or j in team|owned:
            return team
        remove={min(end,key=lambda m:(p.x[m],m))}
        if key in ('B','E'):
            team.add(j)
            trace[j]=2
    else:
        remove=set()
        for j in common&owned:
            first,_,past,now=prices[j]
            if now<past and (key=='J' or past<=first or key=='C' and right!=-1):
                remove.add(j)
    for j in remove:
        trace[j]=1
    return team-remove

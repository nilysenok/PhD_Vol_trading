import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    team=set(p.base)
    i=p.day
    a,one,two=d['ru'][i]
    if a==0:
        return team
    prices={}
    for j in p.first:
        row=d['c'][i-3:i,j].round(12)
        if all(d['fresh'][i-3:i,j]) and min(row)>0 and all(np.isfinite(row)):
            prices[j]=tuple(row)
    if len(prices)<9:
        return team
    owned=set(np.where(held[-1])[0])
    on=p.active
    common=team&p.prev&on&set(prices)
    ratios={j:np.round(c/b,12) for j,(_,b,c) in prices.items()}
    if key in ('A','G','D'):
        up=sum((y>x)*1-(z>y)*1 for x,y,z in prices.values())
        if up<=0 or key=='D' and two!=1 or key=='A' and (one,two)!=(1,1):
            return team
        remove=common-owned
    elif key in ('B','I','E'):
        if (key=='I' and two!=1) or key=='B' and one==1 and two!=1:
            return team
        remove=set()
        for j in common&owned:
            peers=[r for t,r in ratios.items() if t!=j]
            if sum(r<1 for r in peers)>len(peers)/2:
                remove.add(j)
    else:
        if key!='F' and (one,two)!=(1,1):
            return team
        end=[j for j in team-on if j in prices and d['k'][i-2,j] and ratios[j]<1]
        if not end:
            return team
        leave=min(end,key=lambda j:(ratios[j],j))
        valid=(set(p.first[:3])&p.passed&on&set(prices))-team-owned
        better=[j for j in valid if ratios[leave]<ratios[j]<1]
        if not better:
            return team
        remove={leave}
        if key!='J':
            j=min(better,key=lambda t:(-ratios[t],t))
            trace[j]=2
            team.add(j)
    for j in remove:
        trace[j]=1
    return team-remove

import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    i=p.day
    latest=d['metals'][i]
    before=d['metals'][i-1]
    team=set(p.base)
    def rates(t,group):
        return {j:np.round(d['c'][t-1,j]/d['c'][t-2,j],12) for j in group}
    if key in 'CFJ':
        value=None
        if latest[0]:
            if key=='J':
                value=bool(latest[5]==1)
            elif key=='F':
                pool=[j for j in range(17) if all(d['fresh'][i-2:i,j])]
                if len(pool)>=9:
                    value=bool(sum(v>1 for v in rates(i,pool).values())>len(pool)//2)
            else:
                value=list(latest[10:14]).count(1)>=3
        start=s.get('breadth') is True and value is False
        s['breadth']=value
        covered=(s.get('once',set())|set(np.where(fills[-9:]>0)[1]))&p.prev&p.base
        pending=s.get('locked',set()) & p.base
        if start:
            pending.update(j for j in covered if not held[-1,j])
        if value is True:
            pending.clear()
        s.update(once=covered,locked=pending)
        for j in pending:
            trace[j]=1
            team.remove(j)
        return team
    pool={j for j in range(17) if all(d['fresh'][i-3:i,j])}
    if len(pool)<9 or not latest[0]:
        return team
    a,b=rates(i-1,pool),rates(i,pool)
    def center(m):
        q=sorted(np.round(x,10) for x in m[14:])
        return np.round((q[1]+q[2])/2,10)
    for j in p.base & pool:
        if not held[-1,j]:
            continue
        if key in 'ADG':
            if not before[0] or a[j]<=np.median(list(a.values())) or b[j]>=np.median(list(b.values())):
                continue
            if key=='A' and not center(before)>0>center(latest):
                continue
            if key=='G' and not before[5]>0>latest[5]:
                continue
        else:
            if sum(v<1 for v in b.values())<=len(pool)//2:
                continue
            if b[j]>1 and (key=='E' or (key=='I' and latest[5]<0) or
                           (key=='B' and list(latest[10:14]).count(-1)>=3)):
                continue
        team.remove(j)
        trace[j]=1
    return team

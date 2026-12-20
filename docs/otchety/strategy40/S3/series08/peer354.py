import numpy as np

LIVE = "ABCDEFGIJ"


def new_order(d,p,fills,j):
    states=d['hour_k'][:p.day,:,j].flatten()
    false=np.where(~states)[0]
    start=false[-1]+1 if len(false) else 0
    for u in start+np.where(p.orders[start:,j]==1)[0]:
        due=u+d['entry_delay']+(0 if u%9==8 else 1)
        if due<len(fills) and fills[due,j]==1:
            return False
    return True


def review(d,p,key,s,old,held,fills,trace):
    team=set(p.base)
    i=p.day
    present,money,turnover=d['ru'][i]
    if not present or key not in ('G','J') and money!=-1:
        return team
    v={}
    for j in range(17):
        x=d['c'][i-3:i,j].round(12)
        if all(d['fresh'][i-3:i,j]) and min(x)>0 and all(np.isfinite(x)):
            v[j]=tuple(x)
    if len(v)<9:
        return team
    owned=set(np.where(held[-1])[0])
    common=team&set(v)&p.active
    if key in ('A','G','D'):
        ratios=[np.round(t[-1]/t[-2],12) for t in v.values()]
        if np.round(np.median(ratios),12)>=1 or (key=='A' and turnover!=-1):
            return team
        remove={j for j in common-owned if new_order(d,p,fills,j)}
    elif key in ('B','I','E'):
        remove=set()
        for j in common-owned:
            op=np.round(d['hour_o'][i-1,0,j],12)
            if not 0<op<v[j][1]:
                continue
            recover={'B':turnover==1 and op<v[j][2],'I':turnover==1,'E':op<v[j][2]}
            if not recover[key]:
                remove.add(j)
    else:
        better=sum(c>b for a,b,c in v.values())
        previous=sum(b>a for a,b,c in v.values())
        if key=='C' and turnover!=-1 or better>len(v)//2 or better>=previous:
            return team
        remove=common&owned
    for j in remove:
        trace[j]=1
    return team-remove

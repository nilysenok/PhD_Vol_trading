import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    live,left,right,_,_,_,month,day=d['index_notice'][p.day,:8]
    result=set(p.base)
    if key in 'DEF':
        if month not in (3,6,9,12) or day not in range(1,16):
            return result
    elif not live:
        return result
    move={}
    for j in range(17):
        if d['fresh'][p.day-1,j] and d['fresh'][p.day-2,j]:
            move[j]=np.round(d['c'][p.day-1,j]/d['c'][p.day-2,j],12)
    if len(move)>=9:
        size=len(move)
        lower=sum(v<1 for v in move.values())>size//2
        for j in p.base.intersection(move):
            owner=bool(held[-1,j])
            if key in 'ADG':
                denied=not owner and move[j]<1 and (key!='A' or min(left,right)>0)
            elif key in 'BEI':
                denied=owner and lower and (key!='B' or right>left) and move[j]<np.median(list(move.values()))
            else:
                safe=key=='C' and j==p.lead and left>right
                denied=owner and move[j]<1 and not safe
            if denied:
                trace[j]=1
                result.remove(j)
    return result

import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    m=d['balances'][p.day]
    result=set(p.base)
    t=p.day-1
    if key in 'ABC':
        if not m[5] or m[6]!=-1:
            return result
        if key=='B' and (m[1]!=1 or m[9]==1):
            return result
        if key=='C' and not (m[1]==m[2]==1 and m[7]==m[9]==m[10]==-1):
            return result
    elif key in 'DEF':
        if not m[0] or key=='E' and m[1]!=1 or key=='F' and (m[1]!=1 or m[2]!=1):
            return result
    elif not m[16]:
        return result
    for j in p.base:
        if key in 'ADG':
            close,op=np.round([d['hour_c'][t,8,j],d['hour_o'][t,0,j]],12)
            drop=not held[-1,j] and (key=='G' or m[1]!=1)
            drop=drop and np.isfinite([close,op]).all() and 0<close<=op
        elif key in 'BEI':
            last,prev=np.round([d['c'][t,j],d['c'][t-1,j]],12)
            drop=held[-1,j] and d['fresh'][t-1,j] and d['fresh'][t,j]
            drop=drop and np.isfinite([last,prev]).all() and 0<last<prev
        else:
            drop=not held[-1,j] and len(p.y)>=9 and j in p.y
            drop=drop and p.y[j]>1 and any(p.x[k]>p.x[j] for k in p.y)
        if drop:
            result.remove(j)
            trace[j]=1
    return result

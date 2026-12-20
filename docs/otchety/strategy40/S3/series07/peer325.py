import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    t=p.day-1
    def allowed(u):
        a,b,c,_,_,_,m,day=d['index_notice'][u,:8]
        return m in [3,6,9,12] and 0<day<16 if key in 'DEF' else bool(a)
    out=set(p.base)
    f=p.day
    while f>=0 and d['row'][f] and allowed(f):
        f-=1
    f+=1
    if f>=t:
        return out
    left,right=d['index_notice'][p.day,1:3]
    if (key in 'AC' and left==right==0) or (key=='B' and not (left and right)):
        return out
    def price(k,day,j):
        v=np.round(d['hour_'+k][day,0 if k=='o' else 8,j],12)
        if np.isfinite(v) and v>0:
            return v
    valid={}
    for j in range(17):
        x,z=price('o',f,j),price('c',t,j)
        if x and z:
            valid[j]=x,z
    denied=set()
    if key in 'ADG':
        for j in valid.keys() & p.base:
            if held[-1,j]:
                continue
            closes=[price('c',k,j) for k in range(f,p.day)]
            if None not in closes and closes[0]>valid[j][0] and closes==sorted(closes,reverse=True):
                denied.add(j)
    elif key in 'BEI':
        group=[j for j in valid if price('o',t,j) and price('c',f,j)]
        early=sum(price('c',f,j)>valid[j][0] for j in group)
        late=sum(price('o',t,j)>valid[j][1] for j in group)
        if len(group)>=9 and min(early,late)>len(group)//2:
            denied={j for j in group if j in p.base and held[-1,j]}
    elif len(valid)>=9:
        total={j:np.round(b/a,12) for j,(a,b) in valid.items()}
        up=sum(v>1 for v in total.values())
        down=sum(v<1 for v in total.values())
        if key!='C' or not ((up>down and right>left) or (down>up and left>right)):
            mid=np.median(list(total.values()))
            denied={j for j in total.keys() & p.base if held[-1,j] and total[j]<mid}
    for j in denied:
        trace[j]=1
    return out-denied

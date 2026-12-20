import numpy as np

LIVE = "ABCDEFGIJ"


def tick(u,v):
    return int(np.round(np.log(u/v)*10**12))


def review(d,p,key,s,old,held,fills,trace):
    rights=set(p.base)
    i=p.day
    if i<21:
        if key not in 'BEI':
            return rights
    seen=s.setdefault('seen',{})
    for j in range(17):
        if j not in rights or j not in p.prev:
            seen.pop(j,None)
        else:
            recent=fills[-9:,j]
            for z in recent[recent!=0]:
                if z>0:
                    seen[j]=False
                elif j in seen:
                    seen[j]=True
    if i<21:
        return rights
    x=d['c'][i-21:i].T
    def eligible(j):
        return min(x[j])>0 and np.isfinite(x[j]).all() and d['fresh'][i-21:i,j].all()
    own=set(np.flatnonzero(held[-1]))
    for j in p.base:
        if not eligible(j) or not d['k'][i-1,j] or (j in own)!=(key in 'ADG'):
            continue
        prices=x[j]
        if key in 'BEI':
            diff=tick(max(prices[:-1]),prices[-1])
            ban=seen.get(j) and (key=='I' or diff<{'B':1000000000,'E':0}[key])
        else:
            bars=np.array([d['hour_o'][i-20:i,:,j],d['hour_c'][i-20:i,:,j]])
            valid=np.where(np.isfinite(bars).all((0,2))&(bars.min((0,2))>0))[0]
            if len(valid)<10:
                continue
            z=np.sort(np.abs(np.round(np.log(bars[1,valid]/bars[0,valid])*10**12)).ravel())
            size=(z[len(z)//2]+z[(len(z)-1)//2])/2
            if key in 'ADG':
                prev=np.mean(prices[-6:-1])
                now=np.mean(prices[-5:])
                if np.round(now,12)>=np.round(prev,12) or np.round(prices[-1],12)>=np.round(now,12):
                    continue
                loss=tick(prev,now)
                ban=key=='G' or (loss>=size if key=='D' else not (loss<10**9 and size<10**9))
            else:
                if len(own)!=3 or len(own&p.base)!=2:
                    continue
                [left]=own-p.base
                if not eligible(left):
                    continue
                gap=tick(prices[-1],prices[-2])-tick(x[left,-1],x[left,-2])
                ban=key=='J' or gap-size<=(1000000000 if key=='C' else 0)
        if ban:
            trace[j]=1
            rights.remove(j)
    return rights

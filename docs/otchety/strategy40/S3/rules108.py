import numpy as np


def score(cal,k,c,payment,years,live):
    t = np.flatnonzero(k&~np.r_[False,k[:-1]])
    mark = np.flatnonzero(~k&np.r_[False,k[:-1]])
    active = t[-1] if len(t)>len(mark) else None
    age = len(k)-1-active if active is not None else -1
    total,profile = {},[]
    move = np.r_[0,np.diff(np.log(c))]+payment
    for i,j in zip(t,mark):
        if not live[i] or i==0:
            continue
        path = move[i+1:j+1]
        total.setdefault(years[j],[]).append(path.sum()-.001)
        if j-i>age>=0:
            r = path[age:].sum()
            length = abs(path).sum()
            profile.append((r/length if length>1e-14 else 0.,r))
    a,b,d = [np.nan]*3
    if len(total)>=2 and sum(map(len,total.values()))>=3:
        a = np.mean([np.median(row) for row in total.values()])
    if len(profile)>=3:
        x,y = np.array(profile).T
        b = x.mean()
        d = (y+np.minimum(y,0)).mean()-.001
    return a,b,d

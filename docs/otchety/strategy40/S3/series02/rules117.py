"""One fixed monthly opportunity set, different assignment times."""
import numpy as np
import author70


def plan(f,g):
    k = g['k']
    chosen = {name:np.zeros_like(k) for name in 'ABCH'}
    tape = author70.execute(g['o'],k,g['right'],g['month'],1,1,False)
    onset = k & ~np.vstack([np.zeros((1,17),bool),k[:-1]])
    months = np.flatnonzero(f.row&f.reset)
    for start,end in zip(months,np.r_[months[1:],len(f.ds)]):
        if f.seat[start].sum()>=3:
            continue
        eligible = np.flatnonzero(f.passed[start-1]&~f.seat[start]&np.isfinite(f.hh[start-1]))
        names = sorted(eligible,key=lambda j:-f.hh[start-1,j])
        if not names:
            continue
        chosen['H'][start*9:end*9,names[0]] = True
        leaving = f.seat[start-1]&~f.seat[start]&tape['held'][start*9-1]
        sold = False
        for d in range(start,end):
            if d>start and not chosen['A'][d*9].any():
                queue = []
                for j in names:
                    pos = np.flatnonzero(onset[start*9:d*9,j])
                    if len(pos) and k[d*9-1,j]:
                        queue.append((pos[-1],j))
                if queue:
                    name = min(queue,key=lambda p:p[0])[1]
                    chosen['A'][d*9:end*9,name] = True
            if d>start and not sold and (tape['fills'][(d-1)*9:d*9,leaving]<0).any():
                sold = True
                for j in names:
                    if k[start*9-1:d*9,j].all():
                        chosen['B'][d*9:end*9,j] = True
                        break
            if f.seat[start].sum()==2 and d>=3 and not chosen['C'][d*9].any():
                for j in names:
                    test = f.seat[start].copy()
                    test[j] = True
                    if k[d*9-1,j] and f.fresh[d-3:d,test].all():
                        rises = (np.diff(f.close[d-3:d,test],axis=0)>0).sum(1)
                        if rises[1]>rises[0]:
                            chosen['C'][d*9:end*9,j] = True
                            break
    return chosen

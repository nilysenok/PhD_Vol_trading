import numpy as np
from roles3 import check,pick
from night3 import walk


def collect(d):
    counts = {k:np.zeros_like(d['hh'],int) for k in ('A','B','C','D','E','F','okA','okB','okC')}
    def choose(p,held,s,initial,now):
        new = {}
        day = p.day
        def step(j,t):
            z = walk(d,t,t-1,j)
            return tuple(round(v[0],12) for v in z) if z else None
        if now:
            target = pick(p)
            s.update(start=day,waiting={k:{} for k in 'ABCDEF'})
            for key,wait in s['waiting'].items():
                new[key] = target.copy()
                if initial:
                    continue
                inc = sorted(target-held[key])
                if key in 'AD':
                    for j in inc:
                        signal = step(j,day)
                        if signal and signal[0]>0:
                            wait[j] = None
                else:
                    for old,j in zip(sorted(held[key]-target),inc):
                        left,right = step(old,day),step(j,day)
                        if left and right:
                            a,b = left[0],right[0]
                            if ((key in 'BE' and min(a,b)<0<max(a,b)) or
                                    (key in 'CF' and a>max(0,b))):
                                wait[j] = old
                                new[key].add(old)
                for j in wait:
                    counts[key][day,j] = 1
                    new[key].remove(j)
        else:
            for key,wait in s['waiting'].items():
                for j,old in list(wait.items()):
                    approve = key in 'DEF'
                    if key=='A':
                        seq = walk(d,day,s['start'],j)
                        approve = seq and round(sum(seq[1]),12)>0
                    if key=='B':
                        a,b = step(j,day),step(old,day)
                        approve = a and b and all(x>y for x,y in zip(a,b))
                    if key=='C':
                        first = next((v for v in (step(old,t) for t in range(s['start']+1,day+1))
                                      if v),None)
                        approve = first and first[1]<=0
                    if approve:
                        crew = new.setdefault(key,held[key].copy())
                        crew.discard(old)
                        crew.add(j)
                        del wait[j]
                        if key in 'ABC':
                            counts['ok'+key][day,j] = 1
        return new
    r,m = check(d,'ABCDEF',choose)
    return r,m,counts


def schedule(d):
    return collect(d)[:2]

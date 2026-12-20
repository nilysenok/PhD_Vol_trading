import numpy as np


def plan(g):
    eligible = g['k']&g['right']
    masks = {s:np.ones_like(eligible) for s in 'BGCJAH'}
    for j in range(eligible.shape[1]):
        p,o,l = [g[k][:,j] for k in ('c','o','l')]
        cc = p.reshape(-1,9)
        opening = o[::9]
        prior = np.r_[np.nan,cc[:-1,8]]
        down = np.flatnonzero(opening<=prior*.995)
        for day,next_day in zip(down,np.r_[down[1:],len(cc)]):
            a,z = day*9,min(day+2,next_day)*9
            return_at = np.flatnonzero(p[a:z]>=prior[day])
            u = a+return_at[0] if return_at.size else z
            masks['H'][a:u,j] = False
            rise = np.flatnonzero(l[u+1:z]>l[u]) if u<z else []
            masks['A'][a:u+1+rise[0] if len(rise) else z,j] = False
        late = (cc[:,-1]<=opening)&(opening>=1.005*prior)&np.isfinite(cc).all(1)
        for day in np.flatnonzero(late[:-1])+1:
            masks['B'][day*9+3:day*9+9,j] = False
            masks['G'][day*9:day*9+6,j] = False
        signs = np.sign(opening-prior)
        for day in np.flatnonzero(signs[1:]*signs[:-1]>0)+1:
            for k,level in (('J',opening[day-1]),('C',max(opening[day-1],prior[day]))):
                accepted = np.flatnonzero(cc[day]>=level)
                length = accepted[0] if accepted.size else 9
                masks[k][day*9:day*9+length,j] = False
    t = np.arange(len(eligible))[:,None]+1
    last = np.maximum.accumulate(~eligible*t,axis=0)
    return {k:np.maximum.accumulate(v*eligible*np.isfinite(g['c'])*t,axis=0)>last
            for k,v in masks.items()}

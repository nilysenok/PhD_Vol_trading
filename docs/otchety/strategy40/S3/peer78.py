from statistics import median
import numpy as np

E = 1e-12


def remove(history,current,market,reverse=False):
    a = np.array([item[0] for item in history])
    b = np.array([np.atleast_1d(item[market]) for item in history])
    avg = np.mean(b,axis=0)
    u,s,v = np.linalg.svd(b-avg,full_matrices=False)
    if s[0]**2<=E or (len(s)>1 and s[0]**2-s[1]**2<=E):
        return None
    load = -v[0] if reverse else v[0]
    f = ((b-avg)*load).sum(1)
    beta = sum(f*(a-a.mean()))/sum(f*f)
    pred = sum((np.atleast_1d(current[market])-avg)*load)
    return current[0]-pred*beta


def signals(c,j,idx,aligned):
    other = [k for k in range(17) if k!=j]
    rows = {k:[] for k in ('A','A2','B','B2','C','C2')}
    past,errors = [],[]
    for i in range(2,len(idx)):
        end = 9*i+8
        if not (aligned[i-1] and aligned[i] and np.isfinite(c[end-17:end+1,j]).all()
                and np.isfinite(c[end-26:end-8,other]).all()):
            past,errors = [],[]
            continue
        x = np.log(c[end,j]/c[end-9,j])
        y = np.log(c[end-9,other]/c[end-18,other])
        daily = (x,y,np.log(idx[i]/idx[i-1]))
        if len(past)>=45:
            pair = [remove(past[-45:],daily,jj) for jj in (1,2)]
            if None in pair:
                errors = []
            else:
                errors.append(pair)
        past.append(daily)
        if len(past)<10:
            continue
        current = past[-10:]
        own = np.cumsum([v[0] for v in current])
        for suffix,k in (('',0),('2',1)):
            drift = np.cumsum([u-(m if k else median(v)) for u,v,m in current])
            peak = max(0,max(drift[:-1]))
            bottom = min(0,min(drift[:-1]))
            rows['A'+suffix].append((end,drift[-1]-peak>E and own[-1]>E,drift[-1]-bottom < -E))
            gap = sum(u-(m if k else sum(v)/16) for u,v,m in current)
            rows['B'+suffix].append((end,own[-1]-max(0,max(own[:-1]))>E and gap>E,
                                     own[-1]-min(0,min(own[:-1])) < -E))
            if len(errors)>=5:
                r = min(sum(pair[k] for pair in errors[-5:]),sum(item[0] for item in past[-5:]))
                rows['C'+suffix].append((end,r>E,r < -E))
    return {k:tuple(map(np.asarray,zip(*v))) for k,v in rows.items()}

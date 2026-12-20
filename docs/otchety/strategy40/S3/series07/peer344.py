import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    end=p.day
    keep=set(p.base)
    others=p.base&set(np.flatnonzero(held[-1]))
    if end<64 or not others or not all(d['row'][end-64:end]):
        return keep
    flow=d['price_h'][end-63:end].tolist()
    worst=sorted(range(63),key=lambda q:flow[q])[:5]
    for j in p.base-others:
        if not d['k'][end-1,j]:
            continue
        test={j}|others if key in 'BEI' else {j}
        returns={}
        for q in test:
            v=d['c'][end-64:end,q]
            if np.isfinite(v).all() and min(v)>0 and d['fresh'][end-64:end,q].all():
                returns[q]=np.round(np.log(v[1:]/v[:-1])*10**12).astype(int).tolist()
        if set(returns)!=test:
            continue
        if key in 'CFJ':
            ban=max(flow[a] for a in worst)<0 and (key=='J' or
                   sum(returns[j][a] for a in (worst if key=='C' else range(63)))<=0)
        elif key in 'BEI':
            select=others if key=='I' else {j} if key=='E' else test
            ban=sum(all(sum(returns[q][t:t+5])<0 for q in select)
                    for t in (43,48,53,58))>=2
        else:
            path=flow if key=='A' else returns[j]
            level=best=under=0
            for value in path:
                level+=value
                best=max(best,level)
                under=under+1 if level<best else 0
            ban=key=='G' or under>=5
        if ban:
            keep.remove(j)
            trace[j]=1
    return keep

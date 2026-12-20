import numpy as np
from daily3 import take

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if p.meeting:
        return p.base
    top = take(p)
    for j in np.flatnonzero(top&~old):
        seq = []
        for t in range(i-1,-1,-1):
            x = d['hh'][t].round(12)
            valid = d['fresh'][t]&np.isfinite(x)&(x>0)
            if not valid[j]:
                break
            above = valid&((x>x[j])|((x==x[j])&(np.arange(len(old))<j)))
            if t==i-2 and above.sum()<3:
                break
            seq.append((above,valid,np.rint(np.where(valid,x,0.)*1e12).astype(np.int64)))
            if above.sum()>=9:
                break
        if len(seq)<2 or seq[-1][0].sum()<9:
            continue
        higher,good,x = (np.array(a) for a in zip(*seq[::-1]))
        ok = True
        if key=='A':
            ok = (np.diff(higher.sum(1))<=0).all()
        if key=='G':
            ok = (np.diff(x[:,j])>=0).all()
        if key in 'BEI':
            c = d['c'][i-len(seq):i,j]
            steps = np.diff(c)
            adds = steps[steps>0]
            cut = 0 if not len(adds) or key=='E' else (adds.max() if key=='B' else adds[-1])
            ok = (c[-1]-c[0]-cut)/c[0]>1e-12
        if key in 'CFJ':
            jumped = higher[:-1]&~higher[1:]&good[1:]
            if key!='F':
                jumped &= x[:-1]>x[1:]
            if key=='C':
                gap = x[:,j,None]-x
                for b in range(len(jumped)):
                    jumped[b] &= good[b+1:].all(0)&(np.diff(gap[b+1:],axis=0)>=0).all(0)
            ok = jumped.any(0).sum()>=2 and jumped.any(1).sum()>=2
        if ok:
            trace[j] = 1
    if trace.any():
        return top

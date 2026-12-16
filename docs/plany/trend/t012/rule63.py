from common import *

def r63(f,case):
    def select(i):
        hh=f.hh[i-1]
        ids=f.rank[i-1].argsort()
        group=ids[hh[ids]==hh[ids[2]]]
        if len(group)>1 and f.fresh[i-(126 if case=='A' else 63):i,group].all():
            def score(j):
                b=f.m.bars['D'][T[j]]
                l=np.searchsorted(b.cal,i)
                if case=='A':
                    c=f.close[i-126:i,j]
                    return sum(c[k]>max(c[k-63:k]) for k in range(63,126))
                if case=='B':
                    h=f.m.bars['H1'][T[j]]
                    return np.median(np.bincount(h.didx,h.c*h.v)[l-63:l])
                s=slice(l-63,l)
                return (2*b.c[s]>b.h[s]+b.l[s]).sum()
            ids[hh[ids]==hh[ids[2]]]=sorted(group,key=score,reverse=True)
        return ids[:3][f.passed[i-1,ids[:3]]],len(group)>1
    return monthly(f,select)

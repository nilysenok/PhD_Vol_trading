from common import *

def r66(f,case):
    def select(i):
        j=f.rank[i-1].argsort()[:5]
        base=j[:3][f.passed[i-1,j[:3]]]
        j=j[f.passed[i-1,j]]
        if len(base)!=3 or len(j)<4 or not f.fresh[i-64:i,j].all():return base,False
        r=f.ret[i-63:i,j]
        if np.max(abs(np.log1p(r)))>np.log(2):return base,False
        if case=='A':
            if not r.std(0).all():return base,False
            s=np.corrcoef(r.T)
        else:
            x=(r<0).astype(float) if case=='B' else np.minimum(r,0)
            s=x.T@x/63
        z=s[2:,:2].max(1)
        return [*base[:2],j[2+z.argmin()]],(z==z.min()).sum()>1
    return monthly(f,select)

from rules1 import *


def r54(f,case):
    pos={}
    count=0
    night=first=0.
    for j,t in enumerate(T):
        b=f.m.bars['H1'][t]
        x=f.base[t]
        v=x.copy()
        h=f.labels[t].astype('datetime64[h]').astype(int)%24
        z=np.searchsorted(b.day,b.day)
        a,e=edges(x)
        if case=='C':
            close=pd.Series(b.c).shift().rolling(50).max().values
            go=(h==18)&(b.c>close)&(b.c<=f.signal[t][1])&f.seat[b.cal[b.didx],j]&(x==0)&(np.r_[0,x[:-1]]==0)
            v[go]=.5
            ids=np.flatnonzero(go[:-1])
            count+=len(ids)
            night+=np.log(b.o[ids+1]/b.c[ids]).sum()*100/6
            first+=np.log(b.c[ids+1]/b.o[ids+1]).sum()*100/6
        else:
            for i,k in zip(a,np.r_[e,len(x)]):
                o=z[i]
                if not o or h[o]!=10:continue
                gap=b.o[o]-b.c[o-1]
                if case=='A' and h[o-1]==18 and gap>abs(b.c[i]-b.o[o]):
                    level=b.h[o:i+1].max()
                    hit=np.flatnonzero(b.c[i+1:k]>level)
                    v[i:i+1+hit[0] if hit.size else k]=0
                    count+=1
                if case=='B' and i>o and b.c[o]<b.o[o]<b.c[i]:
                    v[i:k]=.5
                    count+=1
        pos[t]=v
    return pos,dict(n=count,night=night,first=first)

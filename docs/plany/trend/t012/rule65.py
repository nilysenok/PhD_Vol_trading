from common import *

def r65(f,case):
    pos={}
    n=0
    for j,t in enumerate(T):
        b=f.m.bars['H1'][t]
        day=b.cal[b.didx]
        d=f.m.bars['D'][t]
        h=f.labels[t].astype('datetime64[h]').astype(int)%24
        x=f.base[t]
        v=x.copy()
        for i in np.flatnonzero((h==10)&f.seat[day,j]&(x==0)&(np.roll(x,1)==0)):
            l=b.didx[i]-1
            if l<0 or d.cal[l]!=day[i]-1:continue
            o,c=b.o[i],b.c[i]
            good={'A':o<c<d.l[l],'B':d.l[l]<=o<c<=(d.l[l]+d.h[l])/2,
                  'C':c<min(o,d.c[l]) and c-b.l[i]>o-c}[case]
            if good:
                n+=1
                k=i
                while k<len(x) and day[k]==day[i] and h[k]<18 and not x[k]:
                    v[k]=.5
                    k+=1
        pos[t]=v
    return pos,dict(entries=n)

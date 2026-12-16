from common import *

def r69(f,case):
    pos={}
    for t in T:
        b=f.m.bars['H1'][t]
        x=f.base[t]
        span=b.h-b.l
        shock=span>pd.Series(span).shift().rolling(50).max().values
        mid=(np.minimum(b.o,b.c)>=b.l+span/4)&(np.maximum(b.o,b.c)<=b.h-span/4)
        mask=shock&(x>0)&(np.r_[0,x[:-1]]>0)&dict(A=b.c>b.o,B=b.c<b.o,C=mid)[case]
        pos[t]=np.where(mask,.5,x)
    return pos,dict(bars=sum(int((pos[t]==.5).sum()) for t in T))

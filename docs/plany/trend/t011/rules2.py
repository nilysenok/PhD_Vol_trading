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

def comparable(b,a,e):
    return (a>=0 and e>a and np.all(np.isfinite(b.v[a:e])&(b.v[a:e]>0))
            and np.all(abs(np.diff(np.log(b.c[a:e])))<=np.log(2)))


def r55(f,case):
    if case=='C':
        def selection(i):
            penalty=np.zeros(17)
            for j,t in enumerate(T):
                b=f.m.bars['H1'][t]
                k=f.last[i-1,j]
                if not comparable(b,k-49,k+1):continue
                q=slice(k-49,k+1)
                h=k-np.argmax((b.v[q]*b.c[q])[::-1])
                penalty[j]=b.c[h]<b.o[h] and b.c[k]<b.h[h]
            z=np.lexsort((f.rank[i-1],penalty))[:3]
            return z[f.passed[i-1,z]],False
        return monthly(f,selection)
    pos={}
    n=0
    for t,b in f.m.bars['H1'].items():
        x=f.base[t]
        v=x.copy()
        h=f.labels[t].astype('datetime64[h]').astype(int)%24
        starts,ends=edges(x)
        for i,k in zip(starts,np.r_[ends,len(x)]):
            if case=='A':
                if not comparable(b,i-50,i+1):continue
                sl=slice(i-50,i)
                if b.v[sl][b.c[sl]>b.o[sl]].sum()<.5*b.v[sl].sum():
                    v[i:k]=.5
                    n+=1
            else:
                assert case=='B'
                for l in np.flatnonzero(h[i+1:k]==18)+i+1:
                    if not comparable(b,i,l+1):break
                    sl=slice(i,l+1)
                    if b.c[l]<b.o[l] and b.c[l]<np.average(b.c[sl],weights=b.v[sl]):
                        v[l:k]=.5
                        n+=1
                        break
        pos[t]=v
    return pos,dict(n=n)

def r56(f,case):
    pos={}
    n=ex=0
    for j,t in enumerate(T):
        b=f.m.bars['H1'][t]
        daily=f.m.bars['D'][t]
        x=f.base[t]
        v=x.copy()
        starts=np.searchsorted(b.day,b.days)
        h=f.labels[t].astype('datetime64[h]').astype(int)%24
        pending=-1
        for k,day in enumerate(b.cal):
            if k==0 or not f.row[day]:continue
            i=starts[k]
            end=starts[k+1] if k+1<len(starts) else len(x)
            if pending>=0:
                v[i:end]=np.maximum(v[i:end],.5)
                out=i if case=='B' or day>pending or not f.seat[day,j] else end
                for l in range(i,min(end,out)):
                    if x[l] or h[l]>=18:
                        out=l
                        break
                v[out:end]=x[out:end]
                if out<end:pending=-1
                continue
            if not f.seat[day,j] or f.on[day-1,j] or b.cal[k-1]!=day-1:continue
            advance=False
            for l in range(i,end):
                if x[l]:break
                if advance:
                    if case=='A' and h[l]>=18:break
                    v[l]=.5
                    continue
                if case=='A':go=h[i]==10 and h[l]<18 and b.o[i]<=daily.h[k-1]<b.c[l]
                elif case=='B':go=h[i]==10 and b.o[i]<daily.l[k-1]<b.c[l]
                else:
                    assert case=='C'
                    go=(h[l]==18 and f.seat[day].sum()==3 and (f.seat[day]&f.on[day-1]).sum()==2
                        and b.c[l]>daily.c[k-1] and b.c[l]>(daily.h[k]+daily.l[k])/2)
                if go:
                    n+=1
                    ex+=int(b.div[i]>0)
                    advance=True
                    v[l]=.5
            if advance and v[end-1]==.5:pending=day+1
        pos[t]=v
    return pos,dict(n=n,on_ex_date=ex)

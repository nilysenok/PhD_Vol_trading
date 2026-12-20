"""Direct integer comparisons on a common binary price scale. No history reader."""
from fractions import Fraction as Q
from math import isfinite
from fields_s605 import SLOTS,WINDOWS,blank
from units01 import require


def scaled(values):
    ratios=[float(x).as_integer_ratio() for x in values]
    base=max(d for n,d in ratios)
    return [n*(base//d) for n,d in ratios],base


def inspect(tape):
    raw=[None]*47
    last=590
    for m,o,h,l,c,v in tape:
        require(type(m) is int and last+10<=m<=1060,"start or overlap")
        require(all(isfinite(z) for z in (o,h,l,c,v)) and 0<l<=min(o,c)<=max(o,c)<=h and v>=0,"OHLCV")
        last=m
        if not m%10:
            raw[(m-600)//10]=(h,l,c,v)
    missing=[i for i,x in enumerate(raw) if x is None]
    zero=[i for i,x in enumerate(raw) if x is not None and x[3]==0]
    bad=set(missing+zero)
    count=lambda a,b:next((i for i in range(a,b+1) if i in bad),-1)
    r=blank()
    r.update(missing=len(missing),zero=len(zero),first_bad=min(bad,default=-1))
    for k,fields in SLOTS.items():
        r["local_"+k]=not bad.intersection(fields)
    defects=[missing,zero,[count(a,b) for a,b in WINDOWS.values()]]
    return raw,r,defects


def solve(tape):
    raw,r,defects=inspect(tape)
    if r["first_bad"]>=0:
        return r,defects,[]
    h,l,c,v=zip(*raw)
    prices,scale=scaled((*h,*l,*c))
    hi,lo,p=prices[:47],prices[47:94],prices[94:]
    weights,_=scaled(v)
    u,f=max(hi[:12]),min(lo[:12])
    j,lj=max(hi[24:30]),min(lo[24:30])
    r.update(F=min(l[:12]),U=max(h[:12]),J=max(h[24:30]),LJ=min(l[24:30]))
    if u==f:
        return dict(r,state="FLAT"),defects,[]
    w=u-f
    m=Q(u+f,2)
    costs=[(a+b+d)*k for a,b,d,k in zip(hi,lo,p,weights)]

    def mean(a,b):
        return Q(sum(costs[a:b+1]),3*sum(weights[a:b+1]))

    def sign(n):
        return int(n>0)-int(n<0)

    def category(s,t):
        return sign(s)*3+sign(t)

    def encoded(x):
        return str(Q(x,scale))

    def pair(i,k):
        return mean(i-11+k,i-6),mean(i-5+k,i)

    trace=[]
    d0=drop=add=0
    active={k:[] for k in "ABC"}
    old_w=None
    for i in range(34,47):
        g=mean(0,i)
        x,y=pair(i,0)
        gap=abs(x-y)
        z=None
        if i==34:
            r.update(side_A=category(p[i]-u,p[i]-g),side_B=category(p[i]-u,p[i]-j),
                     side_C=category(x-m,y-m),W34=encoded(g),X34=encoded(x),Y34=encoded(y),
                     zones=category(lj-f,j-u))
            d0=gap
        else:
            short=pair(i-1,1)
            z=abs(short[0]-short[1])
            drop+=z-prior
            add+=gap-z
        if i==45:
            r.update(W45=encoded(g),AD=p[i]>g,AU=p[i]>u)
        for k,ok in zip("ABC",(p[i]>max(u,g),p[i]>max(u,j),min(x,y)>m)):
            if i>34 and ok:
                if k=="A" and not active[k]:
                    r.update(fall=p[i]<=max(old_w,u),move=sign(p[i]-p[i-1]))
                active[k].append(i)
        trace.append((i,encoded(g),encoded(x),encoded(y),encoded(z) if z is not None else ""))
        old_w,prior=g,gap
    for k,hurdle in zip("ABC",(max(g,u),max(j,u),m)):
        ids=active[k]
        seen=set(ids)
        if r["side_"+k]==4:
            seen.add(34)
        r["first_"+k]=min(ids,default=-1)
        r["last_"+k]=max(ids,default=-1)
        r["up_"+k]=sum(i-1 not in seen for i in ids)
        r["back_"+k]=sum(i+1 not in seen for i in seen if i<46)
        distance=Q(p[-1]-hurdle,w)
        r["h_"+k]=str(distance)
        r["band_"+k]=int(distance>0)+int(2*distance>1)
    a,b,cflag=(abs(r["side_"+k])==2 for k in "ABC")
    new_x=mean(24,28)
    orig_y=mean(29,34)
    cf=min(x,y,p[-1])>m
    s=gap<d0
    au=r["AU"] and p[-1]>u
    ad=r["AD"] and p[-1]>g
    bf=p[-1]>max(u,j)
    r.update(ALL=True,state="READY",AU=au,AD=ad,AJ=au and ad,AF=a and 46 in active["A"],
             A=a and au and ad,BU=p[-1]>u,BJ=p[-1]>j,BF=bf,B=bf and b,
             CM=p[-1]>m,CX=x>m,CY=y>m,CF=cf,CG=cf and cflag,CS=cf and s,C=cf and s and cflag,
             a=a,b=b,c=cflag,s=s,no23_c=(new_x-m)*(orig_y-m)<0,no23_s=gap<abs(new_x-orig_y),
             omit23=encoded(new_x),W46=encoded(g),X46=encoded(x),Y46=encoded(y),
             old=str(d0/w),new=str(gap/w),delta_X=str((x-m)/w),delta_Y=str((y-m)/w),
             drop=str(drop/w),enter=str(add/w),out_only=s and add>=0)
    require(drop+add==gap-d0,"telescoping widths")
    return r,defects,trace

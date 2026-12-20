"""Author. Compute exact means by scaling binary prices and weights to integers."""
from math import gcd


def scale(values):
    ratios=[float(x).as_integer_ratio() for x in values]
    den=max(x[1] for x in ratios)
    return den,[n*(den//d) for n,d in ratios]


def solve(prior,prices,closing):
    den,q=scale([*prior,closing,*(v for row in prices for v in row[:4])])
    _,volume=scale([x[4] for x in prices])
    lo,hi=sorted(q[:6])[1:5:3]
    p=q[6]
    o,h,l,c=[q[7+i::4] for i in range(4)]
    H,F=max(h[:3]),min(l[:3])
    base=dict(L=lo/den,U=hi/den,O=o[0]/den,P=p/den,F=F/den,H=H/den,
              C0=c[0]/den,C1=c[1]/den,C2=c[2]/den,C8=c[8]/den)
    if lo==hi or F==H:
        return dict(**base,state="FLAT")
    top=bottom=0
    above=[]
    trace=[]
    old=[]
    for i,w in enumerate(volume):
        old.append(c[i]*bottom>top)
        top+=(h[i]+l[i]+c[i])*w
        bottom+=3*w
        above.append(c[i]*bottom>top)
        g=gcd(top,den*bottom)
        trace.append(f"{top//g}/{den*bottom//g}")

    def first(test,start=0,last=8):
        return next((i for i in range(start,last+1) if test(i)),-1)
    def inside(i):
        return lo<c[i]<hi

    gap=o[0]<p
    hit=first(lambda i:h[i]>=p) if gap else -1
    g=first(lambda i:c[i]>=p) if gap else -1
    past=first(lambda i:c[i]>p) if gap else -1
    u=first(lambda i:c[i]>=p and above[i],g,6) if g>=0 else -1
    k=first(lambda i:not above[i],u+1,7) if u>=0 else -1
    r=first(lambda i:above[i],k+1) if k>=0 else -1
    accept=first(inside,0,1)
    j=first(lambda i:c[i]>H,3)
    z=inside(8)
    ad=z and c[2]<lo
    bz=z and c[8]>H
    cp=c[8]>p and above[8]
    cu=cp and gap and u>=0
    return dict(**base,state="READY",trace=";".join(trace),
        accepted=accept,back=first(inside,3),jumped=first(lambda i:c[i]>hi,3),
        touch=first(lambda i:h[i]>=H,3),break_high=first(lambda i:h[i]>H,3),j=j,
        hit=hit,g=g,past=past,first_w=first(lambda i:above[i],0,g-1) if g>=0 else -1,
        u=u,k=k,r=r,under=first(lambda i:c[i]<p,u+1) if u>=0 else -1,
        moved_k=k>=0 and old[k],moved_r=r>=0 and not old[r],
        below_r=r>=0 and c[r]<p,same_g=u>=0 and u==g,end_r=r==8,
        A_cell=1+2*((o[0]>=lo)+(o[0]>hi))+(2*c[8]>lo+hi),
        B_cell=1+2*(H>=lo)+(2*(c[8]-H)>H-F),
        C_cell=1+2*(2*(p-o[0])>hi-lo)+(2*(c[8]-p)>hi-lo),
        Q=True,T=j>=0,RH=c[8]>H,Z=z,AD=ad,A=ad and accept>=0,
        BZ=bz,B=bz and j>=0 and inside(j),CP=cp,CF=cp and gap,
        CU=cu,C=cu and k>=0 and r>=0)

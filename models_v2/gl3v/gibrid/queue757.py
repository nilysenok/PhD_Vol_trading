"""K760. Forecast the single target session using only completed positions."""
from decimal import Decimal as D
from fractions import Fraction
import numpy as np
from .queue742 import daily,BROKEN
from .queue746 import support,trainmask
from . import queue746 as k

KEYS=('U','V','Z0','Z5','C0','C5','R0','R5')
ZERO=D(0)
ONE=D(1)


def history(days,values,axis,h,ir):
    ids=days.searchsorted(axis)
    result=np.full((len(ids),2,3),-1,dtype='<i8')
    for t,j in enumerate(ids.tolist()):
        if j+h-28<22:
            continue
        rows=[]
        for shift in [0,5]:
            end=j-shift
            q=end+h-23
            assert 0<=q-22 and end-22<=q<end and days[end-1]<axis[t]
            if ir and BROKEN in days[q-22:end]:
                break
            F=int(values[q-22:q].sum())
            A=int(values[end-22:end].sum())
            if min(F,A)<=0:
                break
            rows.append((F,int(values[q]),A))
        if len(rows)==2:
            result[t]=rows
    return result


def inputs(raw,xp):
    result=np.zeros((*xp.shape,len(KEYS)))
    for row,col in zip(*np.where(raw[:,:,0,0]>0)):
        (F,Y,A),older=raw[row,col].tolist()
        xx=D(float(xp[row,col]))*22*10**12
        z=result[row,col]
        z[0]=float((A-xx)/(A+xx))
        z[1]=float(D(22*Y-F)/(22*Y+F))
        for d,(f,y,a) in enumerate([(F,Y,A),older]):
            v=ONE-(D(22*f)/(21*f+22*y)).sqrt()
            c=ONE-(D(22*(a-y)+f)/(22*a)).sqrt()
            z[2+d]=float(v)
            z[4+d]=float(max(-ONE,c))
            z[6+d]=float(max(v,ZERO))
    assert np.abs(result).max()<=1
    return result


def decimal(x):
    return [D.from_float(float(v)) for v in x]


def solve(x,b,r,w):
    # The linear part is fixed. Represent each x/(1+b+t*x) in binary
    # fixed point at 256 fractional bits. Only t changes, on a dyadic grid.
    cap=1<<64
    scale=1<<256
    rows=[(a,v,y,c) for a,v,y,c in zip(x,b,r,w) if a]
    if not rows:
        return ZERO
    linear=int(sum(a*y/c for a,_,y,c in rows)*scale)
    fixed=[(int(a*scale),int((ONE+v)*scale)*cap*8,c) for a,v,_,c in rows]
    terms=[(a*scale*cap*8,den*c,a*c) for a,den,c in fixed]
    def grad(t):
        g=linear+22*t*(scale//(cap*8))-sum(p//(q+d*t) for p,q,d in terms)
        if abs(g)>10**12:
            return g
        time=Fraction(t,cap*8)
        return sum(Fraction(a)*(Fraction(y)-1/(1+Fraction(v)+time*Fraction(a)))/c
                   for a,v,y,c in rows)+22*time
    def val(t):
        return D(t)/(cap*8)
    lo,hi=-cap,cap
    if grad(lo)>=0:
        return val(lo)
    if grad(hi)<=0:
        return val(hi)
    for _ in range(64):
        mid=(lo+hi)//2
        g=grad(mid)
        if g==0:
            return val(mid)
        if g>0:
            hi=mid
        else:
            lo=mid
    return val((lo+hi)//2)


def stats(archive,cut):
    info=support(archive,cut)
    if not archive:
        return info,dict(fdays=0,fn=0,fnames=0)
    s,v,i,y,xp,z,ok=map(np.concatenate,zip(*archive))
    return info,dict(fdays=len(np.unique(s[ok])),fn=int(ok.sum()),fnames=len(np.unique(i[ok])))


def fit(archive,cut):
    allrows,ready=stats(archive,cut)
    if ready['fdays']<22 or ready['fnames']<17:
        return [ZERO]*8
    s,v,i,y,xp,z,ok=map(np.concatenate,zip(*archive))
    w=np.unique(s,return_counts=True,return_inverse=True)
    counts=w[2][w[1]].tolist()
    r=[a/b for a,b in zip(decimal(y),decimal(xp))]
    u,vv=decimal(z[:,0]),decimal(z[:,1])
    alpha=solve(u,[ZERO]*len(r),r,counts)
    a=[alpha*x for x in u]
    beta=solve(vv,a,r,counts)
    b=[p+beta*t for p,t in zip(a,vv)]
    return [alpha,beta]+[solve(decimal(x),b,r,counts) for x in z[:,2:].T]


def actions(z,theta):
    alpha,beta=theta[:2]
    base=np.array([alpha*u+beta*v for u,v in zip(decimal(z[:,:,0].ravel()),decimal(z[:,:,1].ravel()))],dtype=object)
    out={'L':base.astype(float).reshape(z.shape[:2])}
    inc={}
    for j,key in enumerate(KEYS[2:],2):
        effect=np.array([theta[j]*v for v in decimal(z[:,:,j].ravel())],dtype=object)
        inc[key]=effect.astype(float).reshape(z.shape[:2])
        out[key]=(base+effect).astype(float).reshape(z.shape[:2])
        assert abs(out[key]).max()<=.375
    return out,inc


def effects(y,v,xp,adjust,inc):
    valid=y>0
    w=1/(17*valid.sum(0)[np.where(valid)[1]])
    r=y[valid]/xp[valid]
    for row in k.effects(y,v,xp,adjust):
        name=row['rule']
        del row['route'],row['logpart']
        d=inc[name][valid] if name!='L' else np.zeros(len(w))
        gain=w*(np.log1p(d/(1+adjust['L'][valid]))-r*d)
        yield dict(**row,active=np.count_nonzero(d),benefit=gain[gain>0].sum(),harm=gain[gain<0].sum())

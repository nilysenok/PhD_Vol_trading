"""K805. Ex-post bounds only. No forecast issuance."""
import numpy as np
from . import queue801 as prev


def step(book,h):
    action=prev.actions(book,h)
    B,X=book[:,:,0],book[:,:,1+prev.H.index(h)]
    a=(X-B)/(X+B)
    t=abs(X-B)/np.maximum(B,X)
    w=abs(a)*np.arctanh(2*t/(3+t))
    mass=w.sum(1,keepdims=True)
    mid=(w*abs(a)).sum(1,keepdims=True)/np.where(mass>0,mass,1)
    p=action[0][:,:,0,0]
    np.testing.assert_array_equal(np.sign(p),np.sign(X-B)*np.sign(abs(a)-mid))
    return p,next(prev.support(np.maximum(B,X),action))


def check(a,b):
    if not np.all(abs(a-b)<=1.e-11*np.maximum(1,np.maximum(abs(a),abs(b)))):
        raise ArithmeticError('identity')


def values(B,X,y,p):
    assert (y>0).all() and (B>0).all() and (X>0).all()
    M=np.maximum(B,X)
    l=np.minimum(B,X)
    tau=.5/M
    assert (abs(p)<=tau+1.e-12).all()
    def opt(f):
        return np.clip((f-y)/(y*f),-tau,tau)
    def gain(f,d):
        return np.log1p(f*d)-y*d
    dx=opt(X)
    r=np.where(y<l,opt(l),np.where(y>M,opt(M),0.))
    F=gain(X,dx)
    D=np.where((X-B)*dx>=0,F,0.)
    gB,gX=gain(B,r),gain(X,r)
    R=np.minimum(gB,gX)
    RD=np.where((X-B)*r>=0,R,0.)
    A=np.where(p*dx>0,F,0.)
    RA=np.where(p*r>0,R,0.)
    P=gain(X,p)
    for a,b in [(F,R),(R,RD),(RD,0),(R,RA),(RA,0),(D,RD),
                (F,A),(A,RA),(A,P),(F,D),(D,0)]:
        check(np.maximum(a,b),a)
    check(F-P,(F-A)+(A-P))
    val=dict(F=F,D=D,R=R,RD=RD,A=A,RA=RA,P=P,Bgain=gB,Xgain=gX,
             absolute=abs(np.log1p(X*r)-np.log1p(B*r)))
    count=dict(low=y<l,high=y>M,rejected=(X-B)*r<0,
               wrong=(r!=0)&(r*p<=0),cap=abs(dx)==tau)
    return val,count


def totals(rows,weights,values,counts):
    row=dict(n=int(rows.sum()))
    row.update({k:(a[rows]*weights[rows]).sum() for k,a in values.items()})
    row.update({k:int(a[rows].sum()) for k,a in counts.items()})
    b,x=row['Bgain'],row['Xgain']
    check(min(b,x)-row['R'],(row['absolute']-abs(x-b))*.5)
    return row


def summarize(y,B,X,p):
    ok=y>0
    assert ok.any(0).all()
    weight=np.broadcast_to(1/(17*ok.sum(0)),y.shape)[ok]
    return weight,*values(B[ok],X[ok],y[ok],p[ok])

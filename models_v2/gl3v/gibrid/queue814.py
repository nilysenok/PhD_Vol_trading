"""K817. Matched session positions and within-session timing."""
import numpy as np
from . import queue813 as prev


def sign(x):
    return int(x>1e-12)-int(x< -1e-12)


def decompose(uv):
    # columns U,V,X,Y. Exact aggregation first, masked day calculations second.
    assert uv.shape==(20,4)
    ix=np.flatnonzero((uv[:,0]>0)&(uv[:,1]>0))
    n=len(ix)
    if not n:
        return (0,)*7
    u,v,x,y=uv[ix].astype(float).T
    a,b=x/u,y/v
    alpha,beta=u/u.sum(),v/v.sum()
    g=(alpha*a-beta*b).sum()
    d=((alpha+beta)*(a-b)).sum()*.5
    w=((alpha-beta)*(a+b)).sum()*.5
    assert abs(g-d-w)<1e-11
    if n==1:
        leave=[0.]
    else:
        mask=1.-np.eye(n)
        ua,va=mask*u,mask*v
        leave=((ua/ua.sum(1)[:,None]+va/va.sum(1)[:,None])*(a-b)).sum(1)*.5
    codes=[sign(t) for t in leave]
    bits=[sum(1<<int(i) for i,c in zip(ix,codes) if c==k) for k in (-1,0,1)]
    return n,sign(g),sign(d),sign(w),*bits


def geometry(z):
    p,q=z.T
    result=prev.geometry(prev.rank(p),prev.rank(q))
    return result[4],result[6],int(np.sign(result[5])),int(np.sign(result[7]))


def features(seq,s):
    matched=(seq[:,:,:,0]>=0).all(axis=0)
    s[2:7]=matched@(1<<np.arange(51,dtype='<i8'))
    s[1]=1
    if matched.sum()<120:
        return
    s[1]=2
    pos=np.where(matched[None,:,:,None],seq,0).sum(axis=2)
    total=pos.sum(axis=1)
    s[7:15]=total.T.ravel()
    s[15:17]=geometry(total)[:2]
    allsets=[total]+[total-pos[:,i] for i in range(5)]
    s[17:29]=np.array([geometry(t)[2:] for t in allsets]).T.ravel()
    mirrored=matched[:,:25]&matched[:,50:25:-1]
    delta=np.where(mirrored[None,:,:,None],seq[:,:,50:25:-1]-seq[:,:,:25],0)
    v,u=delta.reshape(20,25,2).transpose(2,0,1)
    uv=np.stack([abs(u).sum(1),abs(v).sum(1),u.sum(1),v.sum(1)],axis=1)
    s[29:]=decompose(uv)


def personal(axis,bars,dates):
    if (np.diff(axis)<=np.timedelta64(0,'D')).any():
        raise ValueError('axis')
    e=prev.energy(prev.grid(bars,axis))
    out=np.zeros((len(dates),36),dtype='<i8')
    out[:,0]=-1
    for s,i in zip(out,axis.searchsorted(dates)):
        if i:
            s[0]=axis[i-1].astype('i8')
        if i>=20 and prev.BAD not in axis[i-20:i]:
            features(e[i-20:i].reshape(4,5,51,2),s)
    return out


def describe(s,other):
    plus,minus=s>0,s<0
    return (plus,minus,plus&~other[0]&~other[1],minus&~other[2]&~other[1],
            (plus&other[0])|(minus&other[2]),(s!=0)&other[1])


def summarize(rows,old):
    assert np.all(rows[:,0]==old[:,0]) and np.all(rows[:,1]>=old[:,1])
    live=rows[rows[:,1]==2]
    info=dict(days=len(rows),cold=(rows[:,1]==0).sum(),short=(rows[:,1]==1).sum(),
              live=len(live),old=(old[:,1]==2).sum(),
              cells=sum(bin(x).count('1') for x in live[:,2:7].ravel()),
              Xfree=(live[:,15]>0).sum(),Lfree=(live[:,16]>0).sum())
    suffix='plus minus stableP stableM flip lost'.split()
    for k,i in [('X',17),('L',23)]:
        other=[(live[:,i+1:i+6]==x).any(1) for x in (-1,0,1)]
        for field,a in zip(suffix,describe(live[:,i],other)):
            info[k+field]=int(a.sum())
    z=live[live[:,29]>=2]
    info.update(daysT=live[:,29].sum(),validT=len(z))
    for field,a in zip(suffix,describe(z[:,31],(z[:,33:]!=0).T)):
        info['D'+field]=int(a.sum())
    info.update(GD=(z[:,30]*z[:,31]<0).sum(),GW=(z[:,30]*z[:,32]<0).sum())
    ok=[len(live)>=22 and info['Xfree']>=2 and min(info['Xplus'],info['Xminus'])>0,
        len(live)>=22 and min(info['XstableP'],info['XstableM'])>0,
        len(z)>=22 and min(info['Dplus'],info['Dminus'])>0]
    return info,np.array(ok)

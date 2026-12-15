"""K748. Estimate historical response, integrate over unseen session dates."""
from hashlib import sha256
import numpy as np
from . import queue743 as g,queue744 as c


def control(day):
    y=c.day(day)
    return np.concatenate([np.eye(7)[c.weekday(day)],(y<=3)[...,None],(y<=7)[...,None]],axis=-1)


def observed(days,s,h,mask):
    features=[]
    for a in days:
        j=(a.searchsorted(s)+h).clip(2,len(a)-1)
        u,q,v=a[j-2],a[j-1],a[j]
        z=c.flags(q,v)-c.flags(u,q)
        features.append(np.column_stack([control(v)-control(q),z.T]))
    return np.stack(features,axis=1)[mask]


def base_expectation(s,p,h,alternative):
    # Distribution of q must count only paths reaching the next opening.
    n,D=p.shape
    future=np.zeros_like(p)
    for j in range(D-2,-1,-1):
        future[:,j]=p[:,j+1]+(1-p[:,j+1])*future[:,j+1]
    count=np.zeros((n,h))
    count[:,0]=1.
    result=np.zeros((n,9))
    if h==1:
        result-=control(s)*(p[:,0]+(1-p[:,0])*future[:,0])[:,None]
    for j in range(D):
        a=p[:,j]
        delta=count[:,-1].copy()
        if h>1:
            delta-=count[:,-2]*future[:,j]
        result+=control(s+j+1)*(a*delta)[:,None]
        count[:,1:]=count[:,1:]*(1-a[:,None])+count[:,:-1]*a[:,None]
        count[:,0]*=1-a
    return result+count.sum(1,keepdims=True)*alternative


def expected(days,s,cut):
    law,_=c.issue(days,s,cut)
    share,_,rate=c.laws([d[d<cut] for d in days],cut)
    days66=s[:,None]+np.arange(1,67)
    grid=c.cell(days66)
    work=grid<5
    index=np.flatnonzero(work.ravel())
    first=work.sum(1).cumsum()-work.sum(1)
    result={}
    for h in c.H:
        q=s if h==1 else days66.ravel()[index[first+h-2]]
        v=days66.ravel()[index[first+h-1]]
        A=control(v)-control(q)
        common={k:base_expectation(s,k*rate[grid],h,A) for k in np.unique(share)}
        x=np.stack([common[k] for k in share],axis=1)
        z=law[h][:,4,:,:,1]-law[h][:,4,:,:,2]
        result[h]=np.concatenate([x,z.transpose(1,2,0)],axis=-1)
    return result


def coefficients(s,i,x,y):
    # Centering in the span of the common calendar. No fit to the query block.
    _,code,n=np.unique(s,return_inverse=True,return_counts=True)
    w=1/n[code]
    a=x[:,:9]
    z=x[:,9:]
    gram=np.einsum('ij,ik,i->jk',a,a,w)
    beta=np.linalg.solve(gram+22*np.eye(9),np.einsum('ij,i,i->j',a,y,w))
    values,U=np.linalg.eigh(gram)
    keep=values>1.e-10*max(1.,values.max())
    inv=np.einsum('ij,kj->ik',U[:,keep]/values[keep],U[:,keep])
    gamma=np.einsum('ij,jk->ik',inv,np.einsum('ij,ik,i->jk',a,z,w))
    res=z-np.einsum('ij,jk->ik',a,gamma)
    assert abs(np.einsum('ij,ik,i->jk',a,res,w)).max()<1.e-8
    energy=np.sum(w[:,None]*res**2,axis=0)
    err=y-np.einsum('ij,j->i',a,beta)
    pooled=np.sum(res*(w*err)[:,None],axis=0)/(22+energy)
    num=np.zeros((17,3))
    den=np.zeros_like(num)
    np.add.at(num,i,res*err[:,None])
    np.add.at(den,i,res**2)
    indiv=(num+22*pooled)/(22+den)
    pooled[energy<=1.e-12]=0
    indiv[:,energy<=1.e-12]=0
    return beta,gamma,energy,pooled,indiv


def issue(past,xtrain,xnew,base,names,params,key):
    s,v,i,raw,data=past
    p,stats=g.center(past,base)
    bits=g.events(raw,data[:,-2:],base)
    y=(bits[:,1]-bits[:,0])/2
    beta,gamma,energy,pooled,indiv=coefficients(s,i,xtrain,y)
    parent=np.einsum('ijk,k->ij',xnew[:,:,:9],beta)
    r=xnew[:,:,9:]-np.einsum('ijk,kl->ijl',xnew[:,:,:9],gamma)
    rules=[('U',0.,np.zeros_like(parent)),('C',0.,parent)]
    for j,l in enumerate('GMF'):
        ok=xtrain[:,j+9]!=0
        params.append(dict(**key,base=base,signal=l,energy=energy[j],theta=pooled[j],
                           dates=len(np.unique(v[ok])),discord=len(np.unique(s[ok&(y!=0)])),
                           **dict(zip(names,indiv[:,j]))))
        rules.append((l,pooled[j],parent+r[:,:,j]*pooled[j]))
        rules.append((l+'i',pooled[j],parent+r[:,:,j]*indiv[:,j]))
    for rule,theta,u in rules:
        pair,d,clipped=g.distribute(p,u if g.available(stats) else np.zeros_like(u))
        yield rule,pair,d,dict(**stats,theta=theta,requests=d.size,changed=(abs(d)>1.e-12).sum(),clipped=clipped)


def extra(s,v,truth,pair,d,ref,center):
    d0=center
    diff=d-d0
    gain=(truth-ref)**2-(truth-pair)**2
    np.testing.assert_allclose(gain.sum(1),2*diff*(truth[:,1]-truth[:,0]-2*d0)-2*diff**2,
                               atol=2.e-15,rtol=0.)
    dates,index,n=np.unique(s,return_inverse=True,return_counts=True)
    _,iv=np.unique(v,return_inverse=True)
    def flips(a):
        b=a/n[index]/len(dates)
        left=b.sum()-np.bincount(iv,weights=b)
        return int((left*np.sign(b.sum())< -1.e-12).sum()) if abs(b.sum())>1.e-12 else 0
    return dict(flipC_end=flips(gain[:,1]),flipC_both=flips(gain.sum(1)))


def score(issued,base,mask,packet,names,outer,key,out,stream):
    s,v,i,raw,data=packet
    truth=g.events(raw,data[:,-2:],base)
    assert np.array_equal(i,np.nonzero(mask)[1])
    groups=[]
    if outer:
        groups=[('ticker',name,i==j) for j,name in enumerate(names)]
        months=s.astype('datetime64[M]')
        groups.extend(('month',str(m),months==m) for m in np.unique(months))
    ref,center=issued[1][1][mask],issued[1][2][mask]
    for rule,pair,d,stats in issued:
        data=pair.astype('<f8').tobytes()
        stream.extend(data)
        k=dict(**key,base=base,rule=rule)
        p,delta=pair[mask],d[mask]
        result=g.measure(s,v,truth,p,delta)
        out['ledger'].append(dict(**k,**stats,**result,**extra(s,v,truth,p,delta,ref,center),sha256=sha256(data).hexdigest()))
        for axis,label,ok in groups:
            result=g.measure(s[ok],v[ok],truth[ok],p[ok],delta[ok])
            out['groups'].append(dict(**k,axis=axis,key=label,**result))

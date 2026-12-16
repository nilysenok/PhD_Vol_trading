"""K823. On one past risk set, separate the target change from the forecast change."""
import numpy as np
from . import queue819 as previous,queue746 as train

CHANNELS='KGE'
H=(1,5,22)
RULES=('B','XP','T0','C_J','L_J')


def modes(z,sign):
    centered=z-z.mean(-1,keepdims=True)
    p=(z*sign[:,None,:]).mean(-1)
    a=p[:,:,None]*p[:,None,:]-np.einsum('itj,isj->its',centered,centered)/240
    w=np.arange(-2,3,dtype=float)
    k=a.sum((1,2))/25
    g=np.einsum('itj,t,j->i',a,w,w)/50
    e=np.einsum('itj,j->i',a,w)/50
    assert (k>=-1/15-1.e-12).all() and (k<=14/15+1.e-12).all()
    assert (g>=-6/125-1.e-12).all() and (g<=84/125+1.e-12).all()
    assert (abs(e)<=14/25+1.e-12).all()
    return np.stack((k,g,e),axis=-1),a


def build(frame,names,s,ready):
    old,codes=previous.build(frame,names,s,ready)
    panel=frame.pivot(index='date',columns='ticker',values='rv')[names]
    dates=panel.index.to_numpy('datetime64[D]').astype('i8')
    data=panel.to_numpy(float)
    cols=np.zeros((*old.shape[:2],6))
    for j in range(len(names)):
        ok=codes[:,j,30]>=0
        if not ok.any():
            continue
        meta=codes[ok,j]
        ix=dates.searchsorted(meta[:,:27])
        assert (dates[ix]==meta[:,:27]).all()
        w=data[:,np.arange(17)!=j][ix]
        assert (w>0).all() and np.isfinite(w).all()
        b=w[:,:22].mean(1,keepdims=True)
        z=np.ascontiguousarray((w[:,22:]-b)/(w[:,22:]+b))
        for r in (0,1):
            sign=2*((meta[:,27+r,None]>>np.arange(16))&1)-1
            v,a=modes(z,sign)
            np.testing.assert_allclose(np.trace(a,axis1=1,axis2=2)/5,old[ok,j,13+r],atol=1.e-14)
            np.testing.assert_allclose(a[:,range(4),range(1,5)].mean(1),old[ok,j,17+r],atol=1.e-14)
            cols[ok,j,r::2]=v
    return np.concatenate([old,cols],axis=2),codes


def design(a,test):
    mu=a.mean(0)
    scale=abs(a-mu).max(0)
    x=previous.normalize(a,mu,scale)
    u=previous.normalize(test,mu,scale)
    fit=np.zeros((len(a),3))
    current=np.zeros((len(test),3))
    for k,j in enumerate((19,21,23)):
        cols=list(range(19))+[j+1]
        beta=np.linalg.lstsq(x[:,cols],x[:,j],rcond=1.e-12)[0]
        resid=x[:,j]-np.einsum('ij,j->i',x[:,cols],beta)
        maximum=abs(resid).max()
        if maximum>1.e-10:
            fit[:,k]=resid/maximum
            current[:,k]=(u[:,j]-np.einsum('ij,j->i',u[:,cols],beta))/maximum
    return fit,current


def prepare(history,cut,z,ok):
    info=train.support(history,cut)
    raw=np.zeros((*ok.shape,3))
    sign=np.zeros((3,17,3),int)
    distinct=np.zeros(3,int)
    rows=np.zeros(17,int)
    if info['n']:
        s,v,i,a,rho=map(np.concatenate,zip(*history))
        assert np.isfinite(rho).all() and (rho>0).all()
        rows=np.bincount(i,minlength=17)
        for j in np.flatnonzero(rows>=22):
            mask=i==j
            x,raw[:,j]=design(np.ascontiguousarray(a[mask]),z[:,j])
            distinct+=np.any(x!=0,axis=0)
            d=np.einsum('nh,nk->hk',rho[mask]-1,x)/len(x)
            sign[:,j]=np.where(abs(d)>1.e-12,np.sign(d),0)
    raw[~ok]=0.
    enabled=((sign!=0).sum(axis=1)>=9)&(info['names']==17)&(info['days']>=22)
    step=sign[:,None,:,:]*raw.clip(-1,1)*enabled[:,None,None,:]
    return info,rows,distinct,sign,enabled,step,(abs(raw)>1+1.e-12).sum(0)


def parts(w,w1,y,y1,f,f1):
    return [w1*(y1/f1-1),w1*(y-y1)/f1,w1*y*(1/f-1/f1),
            (w-w1)*(y/f-1),abs(np.log(f/f1))]


def means(field,mask):
    n=mask.sum(0)
    assert (n>0).all()
    return np.where(mask,field,0).sum(0)/n


def score(w,y,v,f,mask):
    d=w*(y/f-1)
    a=means(d,mask)
    contribution=np.where(mask,d,0)/(17*mask.sum(0))
    _,i=np.unique(v[mask],return_inverse=True)
    day=np.bincount(i.ravel(),weights=contribution[mask])
    assert abs(day.sum()-a.mean())<1.e-11
    return dict(n=mask.sum(),score=a.mean(),curvature=means(w*w*y/f,mask).mean(),
                positive=(a>1.e-12).sum(),peak=day.max(),floor=day.min()),contribution


def report(info,key,z,axis,t,names,labels,bases,out):
    _,rows,_,sign,_,step,clip=info
    matched=np.logical_and.reduce([y>0 for y,_ in labels])
    y1=labels[0][0]
    f1=bases[0]['L_J']
    y,v=labels[z]
    f=bases[z]['L_J']
    k=CHANNELS.index(key['channel'])
    w=step[z,:,:,k]
    breakdown=np.stack([means(val,matched) for val in parts(w,step[0,:,:,k],y,y1,f,f1)],axis=-1)
    np.testing.assert_allclose(breakdown[:,:4].sum(1),means(w*(y/f-1),matched),atol=1.e-11,rtol=1.e-11)
    for j,name in enumerate(names):
        b,u,a,r,d=breakdown[j]
        out['personal'].append(dict(**key,ticker=name,train=rows[j],sign=sign[z,j,k],clip=clip[j,k],
                                    n=(y[:,j]>0).sum(),m=matched[:,j].sum(),
                                    base=b,future=u,anchor=a,residual=r,distance=d))
    for scope,mask in [('all',y>0),('matched',matched)]:
        for rule in RULES:
            result,daily=score(w,y,v,bases[z][rule],mask)
            out['scores'].append(dict(**key,scope=scope,rule=rule,**result))
            if rule=='L_J' and scope=='all' and 'Q' not in key['block']:
                for col,group in [('month',axis.astype('datetime64[M]').astype(str)[:,None]),('t',t)]:
                    for value in np.unique(group):
                        live=mask&(group==value)
                        if live.any():
                            out['groups'].append(dict(**key,axis=col,key=value,n=live.sum(),score=daily[live].sum()))

"""K822. Balanced contrasts with weights assigned before the measured five dates."""
from fractions import Fraction
import numpy as np
from . import queue796 as fit,queue746 as train

PEN=('G','Dg','J')
O=list(range(13))
SETS={'O':O,'C':O+[13],'D':O+[13,15],'L':O+[13,17],
      'H':O+[14],'V':O+[13,16],'W':O+[13,18]}
ORDER=('C_J','D_J','L_J')
LABELS=tuple(k+'_'+m for k in SETS for m in PEN)


def orientation(w):
    units=np.rint(w*1.e12)
    high,total=units.max(1),units.sum(1)
    assert total.max(initial=0.)<2**53
    ok=(total>0).all(1)
    sign=np.empty((2,len(w),16))
    tie=np.zeros(len(w),int)
    for i in np.flatnonzero(ok):
        values=[Fraction(int(x),int(y)) for x,y in zip(high[i],total[i])]
        ix=sorted(range(16),key=values.__getitem__)
        tie[i]=values[ix[7]]==values[ix[8]]
        sign[0,i,ix]=[-1]*8+[1]*8
        sign[1,i,ix]=[1]*4+[-1]*8+[1]*4
    sign[:,~ok]=0.
    return sign,tie,ok


def lag(a):
    return a[:,:-1]*a[:,1:]


def components(z,sign):
    z=np.ascontiguousarray(z)
    u=z.mean(-1)
    sq=z*z
    cube=sq*z
    v=z-u[...,None]
    p=(z*sign[:,None,:]).mean(-1)
    k=(cube*sign[:,None,:]).sum(-1)/16**3
    c=p*p-(v*v).sum(-1)/240
    d=p*p*p-k
    l=lag(p)-lag(v).sum(-1)/240
    assert (c>=-1/15-1.e-12).all() and (c<=14/15+1.e-12).all()
    return [x.mean(-1) for x in (p,k,c,d,l)]


def single(axis,data,s):
    if data.shape!=(len(axis),16) or (np.diff(axis)<=np.timedelta64(0,'D')).any():
        raise ValueError('donors')
    codes=np.full((len(s),31),-1,dtype='<i8')
    result=np.zeros((len(s),19))
    end=axis.searchsorted(s)
    use=np.flatnonzero(end>=27)
    ix=end[use,None]+np.arange(-27,0)
    y=data[ix]
    sign,ties,valid=orientation(y[:,:22])
    use=use[valid]
    if not len(use):
        return result,codes
    sign=sign[:,valid]
    t=axis[ix[valid]].astype('i8')
    assert (t[:,-1]<s[use].astype('i8')).all()
    codes[use,:27]=t
    codes[use,27:29]=((sign>0)@(1<<np.arange(16))).T
    codes[use,29]=ties[valid]
    codes[use,30]=0
    w=y[valid]
    b=w[:,:22].mean(1,keepdims=True)
    z=np.ascontiguousarray((w[:,22:]-b)/(w[:,22:]+b))
    p,k,c,d,l=components(z,sign[0])
    q,r,h,v,f=components(z,sign[1])
    u=z.mean(-1)
    d1=s[use].astype('i8')-t[:,-1]
    d5=t[:,-1]-t[:,-5]
    raw=[a.mean(-1) for a in (u,(z*z).mean(-1),(z*z*z).mean(-1),u*u,u*u*u,
                              lag(u),lag(z).mean(-1))]
    result[use]=np.stack(raw+[p,k,q,r,1-1/d1,1-4/d5,c,h,d,v,l,f],axis=-1)
    assert np.isfinite(result).all()
    return result,codes


def build(frame,names,s,ready):
    panel=frame.pivot(index='date',columns='ticker',values='rv')[names]
    dates=panel.index.to_numpy('datetime64[D]')
    raw=panel.to_numpy(float)
    ok=np.isfinite(raw)&(raw>0)
    if 'IRAO' in names:
        ok[dates==np.datetime64('2015-01-20'),names.index('IRAO')]=False
    values=np.empty((len(s),17,19))
    status=np.empty((len(s),17,31),dtype='<i8')
    for j in range(len(names)):
        keep=np.arange(17)!=j
        good=ok[:,keep].all(1)
        data=np.ascontiguousarray(raw[good][:,keep])
        values[:,j],status[:,j]=single(dates[good],data,s)
    complete=status[:,:,30]>=0
    status[:,:,30][complete]=ready[complete]
    return values,status


def describe(names,codes):
    for j,name in enumerate(names):
        a=codes[:,j]
        use=a[a[:,30]>=0]
        yield dict(ticker=name,days=len(a),complete=len(use),ties=use[:,29].sum(),
                   ready=(a[:,30]>0).sum(),first=use[:,0].min() if len(use) else -1,
                   last=use[:,26].max() if len(use) else -1)


def normalize(z,mu,scale):
    return np.divide(z-mu,scale,where=scale>1.e-12,out=np.zeros_like(z))


def eligible(history,cut):
    info=train.support(history,cut)
    rows=np.zeros(17,int)
    counts=np.zeros(3,int)
    spread=np.zeros(19,bool)
    if info['n']:
        s,v,i,z,y=map(np.concatenate,zip(*history))
        rows=np.bincount(i,minlength=17)
    ids=np.flatnonzero(rows>=22)
    center=np.zeros((len(ids),19))
    scale=np.zeros_like(center)
    x=np.zeros((len(ids),max(rows),19))
    rho=np.zeros(x.shape[:2])
    for k,j in enumerate(ids):
        mask=i==j
        a=np.ascontiguousarray(z[mask])
        center[k]=a.mean(0)
        scale[k]=abs(a-center[k]).max(0)
        spread|=np.ptp(a,axis=0)>1.e-12
        u=normalize(a,center[k],scale[k])
        x[k,:rows[j]]=u
        rho[k,:rows[j]]=y[mask]
        for q,col in enumerate((13,15,17)):
            basis=u[:,O+([] if not q else [13])+[col+1]]
            beta=np.linalg.lstsq(basis,u[:,col],rcond=1.e-12)[0]
            residual=u[:,col]-np.einsum('ij,j->i',basis,beta)
            counts[q]+=np.linalg.norm(residual)>1.e-10
    varied=spread[:11].sum()+spread[13:].sum()
    info.update(active_names=len(ids),varied=varied,c=counts[0],d=counts[1],l=counts[2])
    supported=info['days']>=22 and info['names']==17 and len(ids)>=9 and varied==17 and min(counts)>=9
    return info,rows,(ids,center,scale,x,rho) if supported else None


def pooled(x,y):
    n,_,p=x.shape
    x=x.reshape(-1,p)
    y=y.ravel()
    beta=np.zeros(p)
    for _ in range(100):
        w=y*np.exp(-np.einsum('ij,j->i',x,beta))
        g=np.einsum('ij,i->j',x,1-w)/n+22*beta
        if np.linalg.norm(g)<=1.e-11:
            return np.tile(beta,(n,1)),np.linalg.norm(g)
        h=np.einsum('ip,iq->pq',x*w[:,None],x)/n+22*np.eye(p)
        d=np.linalg.solve(h,-g)
        delta=np.einsum('ij,j->i',x,d)
        linear=(g*d).sum()
        assert linear<0
        alpha=1.
        for _ in range(100):
            u=-alpha*delta
            if u.max()<300 and (w*(np.expm1(u)-u)).sum()/n+11*alpha**2*(d*d).sum()<=-.75*alpha*linear:
                break
            alpha*=.5
        else:
            raise ArithmeticError('step')
        beta+=alpha*d
    raise ArithmeticError('gradient')


def apply(state,rows,z,ok,t0,names):
    pred,params,counts={},[],[]
    if state is not None:
        ids,mu,scale,x,y=state
        test=normalize(z[:,ids],mu,scale)
    for key,cols in SETS.items():
        for mode in PEN:
            rule=key+'_'+mode
            b=np.zeros_like(t0)
            norm=np.zeros(17)
            grad=0.
            clipped=0
            if state is not None:
                design=np.ascontiguousarray(x[:,:,cols])
                beta,grad=pooled(design,y) if mode=='G' else fit.solve(design,y,mode)
                norm[ids]=np.linalg.norm(beta,axis=-1)
                a=test[:,:,cols]
                clipped=((abs(a)>1+1.e-12).any(-1)&ok[:,ids]).sum()
                b[:,ids]=np.einsum('tip,ip->ti',a.clip(-1,1),beta)
                b[~ok]=0.
            pred[rule]=t0*np.exp(b)
            assert np.isfinite(pred[rule]).all() and (pred[rule]>0).all()
            counts.append(dict(rule=rule,changed=(pred[rule]!=t0).sum(),clipped=clipped))
            for j,name in enumerate(names):
                params.append(dict(rule=rule,ticker=name,rows=rows[j],norm=norm[j],grad=grad))
    return pred,params,counts

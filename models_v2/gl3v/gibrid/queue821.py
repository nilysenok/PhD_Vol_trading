"""K824. Three sources of response with common curvature and fixed dated issues."""
import numpy as np
from . import queue820 as prior

ORDER='PMR'
RULES='DAPMR'


def project(u,h):
    b=u/h
    return b/max(1.,2*abs(b).sum())


def design(a,test):
    mu=a.mean(0)
    scale=abs(a-mu).max(0)
    x=prior.previous.normalize(a,mu,scale)
    u=prior.previous.normalize(test,mu,scale)
    fit=np.zeros((len(a),3))
    current=np.zeros((len(test),3))
    for k,j in enumerate((19,21,23)):
        cols=list(range(19))+[j+1]
        beta=np.linalg.lstsq(x[:,cols],x[:,j],rcond=1.e-12)[0]
        resid=x[:,j]-np.einsum('ij,j->i',x[:,cols],beta)
        maximum=abs(resid).max()
        if maximum>1.e-10:
            fit[:,k]=resid/maximum
            current[:,k]=(u[:,j]-(np.ascontiguousarray(u[:,cols])*beta).sum(1))/maximum
    return fit,current


def observations(history,cut,z,ok):
    data=[(s,v[:,2],i,a,rho) for s,v,i,a,rho in history]
    support=prior.prepare(data,cut,z,ok)
    info,rows,_,_,_,_,_=support
    test=np.zeros((*ok.shape,3))
    fit=np.zeros((info['n'],3))
    active=np.zeros(17,bool)
    if not history:
        return support,active,test,None
    s,v,i,a,rho=map(np.concatenate,zip(*history))
    if not ((s<v[:,0])&(v[:,0]<v[:,1])&(v[:,1]<v[:,2])&(v[:,2]<cut)).all():
        raise ValueError('immature triple')
    for j in np.flatnonzero(rows>=22):
        obs=i==j
        if len(np.unique(s[obs]))!=rows[j]:
            raise ValueError('duplicate origin')
        fit[obs],test[:,j]=design(np.ascontiguousarray(a[obs]),z[:,j])
        active[j]=(fit[obs]!=0).any(0).all()
    test[~ok]=0.
    return support,active,test.clip(-1,1),(s,v,i,fit,rho)


def peers(s,v,r):
    dates=np.column_stack([s,v])
    _,group=np.unique(dates,axis=0,return_inverse=True)
    group=group.ravel()
    total=np.bincount(group,weights=r)[group]-r
    count=np.bincount(group)[group]-1
    return np.divide(total,count,where=count>=9,out=np.ones_like(r)),count>=9


def personal(x,r,v,m):
    points=x*(r-1)[:,None]
    d=points.sum(0)
    _,g=np.unique(v,return_inverse=True)
    grouped=np.zeros((g.max()+1,3))
    np.add.at(grouped,g.ravel(),points)
    sg=np.sign(d)
    robust=sg*np.maximum(0.,abs(d)-(sg*grouped).max(0))
    relative=(x*(r-m)[:,None]).sum(0)
    h=22.+np.exp(.5)*(r*(x*x).sum(1)).sum()
    return h,d,project(d,h),project(robust,h),project(relative,h)


def train(prepared,k,names):
    support,available,test,data=prepared
    info,rows,_,_,enabled,_,_=support
    use=available&bool(enabled[k].all() and available.sum()>=9)
    hs=np.zeros(17)
    grad=np.zeros((17,3))
    b={name:np.zeros_like(grad) for name in RULES}
    together=np.zeros(17,int)
    records={}
    if use.any():
        s,v,i,x,rho=data
        a=use[i]
        m,paired=peers(s[a],v[a,k],rho[a,k])
        for j in np.flatnonzero(use):
            sub=i[a]==j
            together[j]=paired[sub].sum()
            row=(x[i==j],rho[i==j,k],v[i==j,k])
            records[j]=row
            hs[j],grad[j],b['D'][j],b['P'][j],b['R'][j]=personal(*row,m[sub])
        b['A'][use]=b['D'][use].mean(0)
        for j in np.flatnonzero(use):
            b['M'][j]=b['D'][use&(np.arange(17)!=j)].mean(0)
    distinct={'distinct'+key:(abs(b[key]-b['D']).max(1)>1.e-12).sum() for key in ORDER}
    meta=dict(**info,active_names=available.sum(),common=(together>=22).sum(),**distinct)
    ready=use.any() and meta['common']>=9 and min(distinct.values())>=9
    table=[]
    for j,name in enumerate(names):
        line=dict(ticker=name,rows=rows[j],active=int(use[j]),common=together[j],H=hs[j])
        for key,arr in [('d',grad),*b.items()]:
            line.update({key+c:value for c,value in zip(prior.CHANNELS,arr[j])})
        table.append(line)
    return meta,table,ready,(test,b,hs,grad,records)


def price(x,r,v,b,d,h,key):
    t=(x*b).sum(1)
    cost=r*np.expm1(-t)+t
    value=cost.sum()+11*(b*b).sum()
    bound=-(d*b).sum()+h*(b*b).sum()/2
    assert value<=bound+1.e-10*max(1.,abs(bound))
    if key in 'DP':
        assert bound<=1.e-10
    if key=='P':
        _,g=np.unique(v,return_inverse=True)
        assert value-np.bincount(g.ravel(),weights=cost).min()<=1.e-10*max(1.,abs(value))
    return value,bound


def issue(state,names,parent):
    test,b,hs,grad,records=state
    out,table={},[]
    for key,beta in b.items():
        shift=np.einsum('tij,ij->ti',test,beta)
        assert abs(shift).max()<=.5+1.e-11
        out[key]=parent*np.exp(shift)
        assert np.isfinite(out[key]).all() and (out[key]>0).all()
        for j,name in enumerate(names):
            delta=bound=0.
            if j in records:
                delta,bound=price(*records[j],beta[j],grad[j],hs[j],key)
            table.append(dict(rule=key,ticker=name,delta=delta,bound=bound,norm=abs(beta[j]).sum(),
                              change=(abs(shift[:,j])>1.e-12).sum()))
    return out,table

"""K826. Compare mature issuer gradients without a new forecast."""
import numpy as np

CH='VQX'


def pieces(x,r,idx):
    _,g=np.unique(idx,axis=0,return_inverse=True)
    g=g.ravel()
    m=np.bincount(g)[g]
    totals=np.bincount(g,weights=r)[g]
    means=np.column_stack([np.bincount(g,weights=t)[g]/m for t in x.T])
    supported=m>=10
    other=np.divide(totals-r,m-1,out=np.zeros_like(r),where=supported)
    delta=np.where(supported,r-other,0.)
    q=np.where(supported,r/(totals/m)-1,0.)
    np.testing.assert_allclose(delta[supported],
                               (q*totals/np.maximum(m-1,1))[supported],atol=1.e-11,rtol=1.e-11)
    return m,delta,q,x-means


def effective(z):
    w=np.linalg.norm(z,axis=1)
    return w.sum()**2/(w*w).sum() if w.sum()>1.e-12 else 0.


def angle(left,right):
    u,v=map(np.linalg.norm,(left,right))
    if min(u,v)<=1.e-12:
        return 0.,0.,False
    c=np.dot(left,right)/(u*v)
    s=np.linalg.norm(np.cross(left,right))/(u*v)
    return c,s,s>1.e-9 or c<0.


def measure(s,v,i,x,r):
    a,d,_,_=pieces(x,r,np.column_stack([s,v]))
    b,e,q,z=pieces(x,r,v)
    assert (b>=a).all()
    mask=b>=10
    assert (z[mask]**2).sum()<=(x[mask]**2).sum()+1.e-9
    return i,a,b,x,z,np.stack([x*d[:,None],x*e[:,None],x*q[:,None],z*q[:,None]],axis=1)


def profile(j,record):
    vectors=np.zeros((4,3))
    fields=dict(pair=0,same=0,changed=0,energy=0.,remaining=0.,ratio=0.,effQ=0.,effX=0.)
    if record is not None:
        i,a,b,x,z,contribution=record
        own=i==j
        both=own&(b>=10)
        before=(x[both]**2).sum()
        after=(z[both]**2).sum()
        fields.update(pair=(own&(a>=10)).sum(),same=both.sum(),changed=(both&(b>a)).sum(),
                      energy=before,remaining=after,ratio=after/before if before>1.e-12 else 0.,
                      effQ=effective(contribution[both,2]),effX=effective(contribution[both,3]))
        vectors=contribution[own].sum(0)
    for k,vec in zip('PVQX',vectors):
        fields.update({k+name:value for name,value in zip('KGE',vec)})
    tests=[fields['pair']>=22 and fields['changed']>=22,
           fields['same']>=22 and fields['effQ']>=9,
           fields['same']>=22 and fields['effX']>=9]
    flags={}
    for k,left,right,ok in zip(CH,vectors,vectors[1:],tests):
        c,sine,diff=angle(left,right)
        fields['c'+k]=c
        fields['s'+k]=sine
        flags[k]=int(ok and diff)
    return dict(**fields,**flags)


def collect(prepared,h,names,history):
    data=prepared[-1]
    enabled=np.array([row['active'] for row in history],bool)
    record=None
    if enabled.any():
        s,v,i,x,rho=data
        a=enabled[i]
        record=measure(s[a],v[a,h],i[a],x[a],rho[a,h])
    values=[]
    for j,item in enumerate(history):
        result=profile(j,record if enabled[j] else None)
        assert result['pair']==item['common']
        values.append(dict(ticker=names[j],rows=item['rows'],active=item['active'],**result))
    summary={k:sum(row[k] for row in values) for k in ('pair','same','changed','energy','remaining')}
    a,b=summary['energy'],summary['remaining']
    summary['ratio']=b/a if a>1.e-12 else 0.
    summary.update({k:sum(row[k] for row in values) for k in CH})
    return values,summary

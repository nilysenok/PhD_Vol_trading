"""K825. Conditional assignment moments and ex-post attribution by target date."""
import numpy as np

PAIRS=[('L_J',r) for r in 'DAPMR']+[('D',r) for r in 'PMR']
STATS='SJHNA'


def panels(y,v,base,rule):
    ok=y>0
    assert (ok.sum(0)>0).all() and not np.isnat(v[ok]).any()
    w=np.broadcast_to(1./(17*ok.sum(0)),y.shape)
    date,idx=np.unique(v[ok],return_inverse=True)
    j=np.where(ok)[1]
    ix=(idx.ravel(),j)
    if len(np.unique(ix[0]*17+j))!=len(j):
        raise ValueError('duplicate label date for an issuer')
    c,a,b=np.zeros((3,len(date),17))
    c[ix]=w[ok]
    a[ix]=w[ok]*(y[ok]/base[ok])
    b[ix]=np.log(rule[ok]/base[ok])
    return date,c,a,b


def aggregate(c,a,b):
    valid=c>0
    t=np.exp(-b)
    z=[valid.astype(float),c,a,a*t,c*b,t*valid,b*valid]
    m,w,u,v,l,t1,b1=[x.sum(1) for x in z]
    assert (m>0).all() and (u>0).all() and (v>0).all()

    def parts(m,w,u,v,l,t1,b1):
        s=u-v-l
        j=w*np.log(u/v)-l
        n=u*(1-t1/m)-w*b1/m
        return s,j,s-j,n,s-n

    values=parts(m,w,u,v,l,t1,b1)
    left=[]
    for matrix,total in zip(z,[m,w,u,v,l,t1,b1]):
        left.append(total[:,None]-matrix)
    live=left[0]>0
    without=parts(*[np.where(live,x,1.) for x in left])
    influence={key:np.where(live,x,0.).sum(0) for key,x in zip(STATS,without)}
    ac,cc,tc,bc=[np.where(valid,x-y[:,None]/m[:,None],0.) for x,y in
                 [(a,u),(c,w),(t,t1),(b,b1)]]
    centered=ac[:,:,None]*tc[:,None,:]+cc[:,:,None]*bc[:,None,:]
    var=np.where(m>1,(centered**2).sum((1,2))/np.maximum(m-1,1),0.)
    return dict(m=m.astype(int),W=w,U=u,V=v,**dict(zip(STATS,values)),perm=var),influence


def summarize(x):
    mass=x.sum()
    best=max(0.,np.convolve(x,np.ones(27),mode='valid').max()) if len(x)>=27 else mass
    return dict(mass=mass,up=x.clip(min=0).sum(),down=x.clip(max=0).sum(),
                one=mass-max(0.,x.max()),span=mass-best)


def analyze(key,names,y,v,f,g,out,year):
    date,c,a,b=panels(y,v,f,g)
    d,inf=aggregate(c,a,b)
    extra={col+term:value for col in 'SJA' for term,value in summarize(d[col]).items()}
    row=dict(**key,n=int(d['m'].sum()),dates=len(date),perm=d['perm'].sum(),H=d['H'].sum(),N=d['N'].sum(),**extra)
    out['totals'].append(row)
    if year:
        out['days'].extend(dict(**key,date=str(t),**{k:x[i] for k,x in d.items()}) for i,t in enumerate(date))
        for i,name in enumerate(names):
            out['influence'].append(dict(**key,ticker=name,**{k:x[i] for k,x in inf.items()}))
        months=date.astype('datetime64[M]')
        for m in np.unique(months):
            out['yearpart'].append(dict(**key,month=str(m),**{k:d[k][months==m].sum() for k in [*STATS,'perm']}))
    return row['Smass']


def gates(totals,inf,support):
    for (tag,h),data in totals.groupby(['branch','h']):
        for base,rule in PAIRS:
            x=data[(data.base==base)&(data.rule==rule)].set_index('block')
            z=inf[(inf.branch==tag)&(inf.h==h)&(inf.base==base)&(inf.rule==rule)]
            assert len(z)==17
            robust=z[list('SJA')].gt(1.e-12).all().all()
            active=support.loc[(tag,slice(None),h),'active'].droplevel(['branch','h']).reindex(x.index)
            assert not active.isna().any()
            one=x[[c+'one' for c in 'SJA']].gt(1.e-12).all(axis=1)&active.eq(1)
            span=x[[c+'span' for c in 'SJA']].gt(1.e-12).all(axis=1)&active.eq(1)&x.dates.ge(27)
            q=x.index.str.contains('Q')
            wins=(one&span)[q].sum()
            a,b=one[~q].item(),span[~q].item()
            yield dict(branch=tag,h=h,base=base,rule=rule,wins_one=one[q].sum(),wins_span=span[q].sum(),
                       outer_one=int(a),outer_span=int(b),robust=int(robust),wins=wins,
                       passed=int(wins*4>=3*q.sum() and a and b and robust))

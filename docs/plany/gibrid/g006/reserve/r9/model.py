"""Finite conditional rate distortion. R9 c6b68beac. No forecasting."""
from decimal import Decimal as D, localcontext
import numpy as np

PAD=1e-9
FLOOR=1e-15


def choose_precise(lo,hi,a,b,j,m):
    """Sign of 2*gridpoint - ln a - ln b. True ties go to a."""
    with localcontext() as ctx:
        ctx.prec=72
        x,y,u,v=[D.from_float(float(z)).ln() for z in (lo,hi,a,b)]
        d=2*((m-j)*x+j*y)-m*(u+v)
        if abs(d)>D('1e-55'):
            return d>0
    # Compare exact powers of positive dyadic rationals.
    p,q,r,s=[float(z).as_integer_ratio() for z in (lo,hi,a,b)]
    return (p[0]**(2*(m-j))*q[0]**(2*j)*(r[1]*s[1])**m >
            p[1]**(2*(m-j))*q[1]**(2*j)*(r[0]*s[0])**m)


def matrix_index(f,kind):
    if not (np.isfinite(f)&(f>0)).all() or f.ndim!=2:
        raise ValueError('f')
    n,d=f.shape
    if kind=='index':
        return np.broadcast_to(np.arange(d,dtype='<i4'),f.shape)
    order=np.argsort(f,kind='stable',axis=1).astype('<i4')
    if kind=='rank':
        return order
    if kind!='grid':
        raise ValueError('decoder')
    ans=np.empty_like(order)
    j=np.arange(d)
    m=d-1
    for i in range(n):
        row=f[i,order[i]]
        unique=np.r_[True,row[1:]!=row[:-1]]
        choices=order[i,unique]
        if len(choices)==1:
            ans[i].fill(choices[0])
            continue
        vals=row[unique]
        logs=np.log(vals)
        target=logs[0]+(logs[-1]-logs[0])*(j/m)
        mid=(logs[1:]+logs[:-1])/2
        k=np.searchsorted(mid,target,side='left')
        eps=128*np.finfo(float).eps*max(1.,abs(logs[0]),abs(logs[-1]))
        left=np.searchsorted(mid,target-eps)
        right=np.searchsorted(mid,target+eps,side='right')
        for col in np.flatnonzero(left!=right):
            a,b=left[col],right[col]
            while a<b:
                c=(a+b)//2
                if choose_precise(vals[0],vals[-1],vals[c],vals[c+1],int(col),m):
                    a=c+1
                else:
                    b=c
            k[col]=a
        ans[i]=choices[k]
        if ans[i,0]!=choices[0] or ans[i,-1]!=choices[-1]:
            raise ArithmeticError('grid endpoints')
    return ans


def blocks(counts):
    start=0
    for n in counts:
        yield slice(start,start+n)
        start+=n


def entropy(p):
    positive=p[p>0]
    return -float(np.dot(positive,np.log2(positive)))


def boundaries(L,counts):
    if not ((np.isfinite(L)&(L>=0)).all() and min(counts)>0 and sum(counts)==len(L)):
        raise ValueError('invalid loss panel')
    best=L.argmin(axis=1).astype('<i4')
    mins=L[np.arange(len(L)),best]
    b=c=price=0.
    fixed=[]
    for part in blocks(counts):
        v=L[part].mean(axis=0)
        fixed.append(int(v.argmin()))
        b+=mins[part].mean()/len(counts)
        c+=v.min()/len(counts)
        prob=np.bincount(best[part],minlength=L.shape[1])/len(best[part])
        price+=entropy(prob)/len(counts)
    return b,c,price,best,np.array(fixed,dtype='<i4'),mins


def slope_step(L,mins,parts,q,s,counts):
    scales=[]
    normal=[]
    loss=info=dual=0.
    for i,part in enumerate(parts):
        y=L[part]
        kernel=np.exp2(-s*(y-mins[part,None]))
        x=q[i]
        n=counts[i]
        for _ in range(32):
            z=np.einsum('ij,j->i',kernel,x)
            if np.any(z<=0) or not np.isfinite(z).all():
                raise ArithmeticError('partition')
            x=x*np.einsum('ij,i->j',kernel,1/(n*z))
            np.maximum(x,FLOOR,out=x)
            x/=x.sum()
        q[i]=x
        if not (np.isfinite(x)&(x>0)).all():
            raise ArithmeticError('marginal')
        z=np.einsum('ij,j->i',kernel,x)
        if np.any(z<=0) or not np.isfinite(z).all():
            raise ArithmeticError('zero normalizer')
        M=np.einsum('ij,i->j',kernel,1/(n*z)).max()
        a=s*mins[part]-np.log2(z)-np.log2(max(1.,M))-PAD
        lhs=np.einsum('ij,i->j',kernel,np.exp2(a-s*mins[part])/n)
        if not (np.isfinite(lhs).all() and lhs.max()<=1-1.e-10):
            raise ArithmeticError('dual')
        scales.append(lhs.max())
        normal.append(a)
        P=kernel*x
        P/=z[:,None]
        qp=P.mean(axis=0)
        if (not np.isfinite(P).all() or abs(P.sum(axis=1)-1.).max()>1.e-11
                or (P<0).any() or abs(qp.sum()-1)>1.e-11):
            raise ArithmeticError('channel')
        lp=np.zeros_like(P)
        np.log2(P,out=lp,where=P>0)
        info+=(np.einsum('ij,ij->',P,lp)/n+entropy(qp))/len(parts)
        loss+=np.einsum('ij,ij->',P,y)/(n*len(parts))
        dual+=a.mean()/len(parts)
    if not np.isfinite([loss,info,dual]).all() or info < -1e-10:
        raise ArithmeticError('channel moments')
    return loss,info,dual,np.concatenate(normal),np.array(scales)


def search(L,counts,target=.310):
    b,c,price,first,constant,mins=boundaries(L,counts)
    rows=[]
    cert=dict(first=first,constant=constant,counts=np.array(counts,dtype='<i4'))
    lower=0.
    upper=price+PAD if b<=target else np.inf
    il=-2
    iu=-1
    status='numerical'
    if min(abs(c-target),abs(b-target))<=1.e-10:
        status='boundary_uncertain'
    elif c<target:
        upper=0.
        iu=-2
        status='zero'
    elif b>target:
        status='infeasible'
    else:
        parts=list(blocks(counts))
        q=np.full((len(counts),L.shape[1]),1/L.shape[1])
        ss,qs,aa,ms=[],[],[],[]
        def measure(s):
            nonlocal upper,lower,il,iu
            k=len(rows)
            loss,info,offset,a,M=slope_step(L,mins,parts,q,s,counts)
            dual=offset-s*target
            feasible=bool(loss<=target-1.e-8)
            lo=max(0.,dual-PAD)
            up=info+PAD if loss<=target else np.inf
            if lo>lower:
                lower,il=lo,k
            if up<upper:
                upper,iu=up,k
            rows.append(dict(step=k,s=s,loss=loss,info=info,dual=dual,max_lhs=M.max(),
                             feasible=bool(loss<=target),bisect_feasible=feasible,lower=lo,upper=up))
            ss.append(s)
            qs.append(q.copy())
            aa.append(a)
            ms.append(M)
            if upper<lower:
                raise ArithmeticError('incompatible bounds')
            return feasible
        for exponent in range(17):
            hi=float(2**exponent)
            if measure(hi):
                lo=0.
                for _ in range(18):
                    mid=(lo+hi)/2
                    if measure(mid):
                        hi=mid
                    else:
                        lo=mid
                break
        else:
            status='no_crossing'
        cert.update(s=np.array(ss),q=np.stack(qs),loga=np.stack(aa),max_lhs=np.stack(ms))
    d=dict(b=b,c=c,D=target,lower=lower,upper=upper,gap=upper-lower,
           best_lower=il,best_upper=iu,status=status,first_info=price)
    return d,rows,cert

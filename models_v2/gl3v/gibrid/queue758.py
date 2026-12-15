"""K761. Personal vs pooled response to known impulse expiry."""
from decimal import Decimal as D
from functools import lru_cache
import numpy as np
from . import queue756 as u,queue757 as z,queue746 as prev

ONE=D(1)
ZERO=D(0)
KEYS='OBJ'


def donor_grid(hist,s,h,raw):
    times=np.unique(np.concatenate([d[d<s[-1]] for d,_,_ in hist]))
    # No later q can enter earlier rows. Only the exact recorded position is read.
    src=u.current(hist,times)[:,:,:2]
    packed=np.full((len(s),17,2,17,2),-1,dtype='<i8')
    for i,(days,_,_) in enumerate(hist):
        rows=np.flatnonzero(raw[:,i,0,0]>0)
        q=days.searchsorted(s[rows])+h-23
        query=days[q[:,None]-np.array([0,5])]
        assert (query<s[rows,None]).all()
        k=times.searchsorted(query)
        assert np.array_equal(query,times[k])
        packed[rows,i]=src[k]
        np.testing.assert_array_equal(packed[rows,i,:,i],raw[rows,i,:,:2])
    return packed


def release(f,y):
    if f<0:
        return None
    if 22*y<=f:
        return ZERO
    return ONE-(D(22*f)/(21*f+22*y)).sqrt()


def exposure(own,peers):
    n=len(peers)
    values=[v for v in peers if v>0]
    k=len(values)
    total=sum(values,ZERO)
    if k<=1:
        spread=ZERO
    elif min(values)==max(values):
        spread=D(n*(k-1))/(k*(n-1))
    else:
        spread=(ONE-sum(t*t for t in values)/(total*total))*n/(n-1)
    return own,total/n,spread,own*(2*spread-1)


def features(packed):
    ready=(packed[...,0]>0).sum(axis=-1).min(axis=-1)>=9
    out=np.zeros((*ready.shape,2,4))
    # Local memo only. Same integer pair and formula, no persistent fitted data.
    value=lru_cache(None)(release)
    for t,i in zip(*np.where(ready)):
        for shift in range(2):
            v=[value(f,y) for f,y in packed[t,i,shift].tolist()]
            own=v.pop(i)
            assert own is not None
            out[t,i,shift]=exposure(own,[a for a in v if a is not None])
    assert abs(out).max()<=1
    return ready,out


def stats(archive,cut):
    info,ready=z.stats(archive,cut)
    act={}
    passed=True
    for j,key in zip((0,1,3),KEYS):
        for d in (0,1):
            days=names=0
            if archive:
                s,_,i,_,_,inputs,_=map(np.concatenate,zip(*archive))
                active=inputs[:,d,j]!=0
                days=len(np.unique(s[active]))
                names=len(np.unique(i[active]))
            act['days'+key+str(5*d)]=days
            act['names'+key+str(5*d)]=names
            passed=passed and days>=22 and names>=9
    return info,ready,act,passed and ready['fdays']>=22 and ready['fnames']==17


def cap(a):
    return min(D('.125'),max(-D('.125'),a))


def slopes(x,parent,ratios,counts,ids):
    cross=curv=ZERO
    sx=[ZERO]*17
    sv=[ZERO]*17
    for v,b,r,n,i in zip(x,parent,ratios,counts,ids):
        inv=ONE/(ONE+b)
        g=v*(inv-r)
        h=(v*inv)**2
        cross+=g/n
        curv+=h/n
        sx[i]+=g
        sv[i]+=h
    common=cap(cross/(22+curv))
    return common,[cap((g+22*common)/(22+h)) if h else common for g,h in zip(sx,sv)]


def combine(matrix,coeffs):
    return [a*coeffs[0]+b*coeffs[1]+d*coeffs[2] for a,b,d in zip(*matrix[:3])]


def fit(archive,cut):
    result={}
    if not stats(archive,cut)[-1]:
        for d in (0,5):
            result[d]=([ZERO]*3,[(ZERO,[ZERO]*17)]*3)
        return result
    s,v,i,y,xp,signals,ok=map(np.concatenate,zip(*archive))
    _,inv,ns=np.unique(s,return_counts=True,return_inverse=True)
    counts=ns[inv].tolist()
    ids=i.tolist()
    ratios=[a/b for a,b in zip(z.decimal(y),z.decimal(xp))]
    cold=[ZERO]*len(i)
    for shift in (0,1):
        inputs=[z.decimal(a) for a in signals[:,shift].T]
        factors=[slopes(x,cold,ratios,counts,ids) for x in inputs[:3]]
        common=[a[0] for a in factors]
        parent=combine(inputs,common)
        joint=slopes(inputs[3],parent,ratios,counts,ids)
        result[5*shift]=(common,factors[:2]+[joint])
    return result


def actions(x,theta):
    forecasts={}
    for shift in (0,5):
        common,model=theta[shift]
        matrix=[z.decimal(v.ravel()) for v in np.moveaxis(x[:,:,shift//5],-1,0)]
        a=combine(matrix,common)
        tail=str(shift)
        forecasts['L'+tail]=np.array(a,dtype=float).reshape(-1,17)
        for key,j,(g,w) in zip(KEYS,[0,1,3],model):
            base=a if key=='J' else [ZERO]*len(a)
            for letter,coeff in [('G',[g]*17),('I',w),('S',w[-1:]+w[:-1])]:
                if shift and letter!='I':
                    continue
                b=[float(p+v*coeff[k%17]) for k,(p,v) in enumerate(zip(base,matrix[j]))]
                forecasts[key+letter+tail]=np.array(b).reshape(-1,17)
    assert max(np.max(abs(b)) for b in forecasts.values())<=.5
    order=['L0','L5']+[k+t for k in KEYS for t in ['G0','I0','S0','I5']]
    return {k:forecasts[k] for k in order}


def parts(y,xp,adj,key):
    valid=y>0
    inputs=[y,xp]+[adj[key+suffix] for suffix in ('I0','S0','G0')]
    cols=[z.decimal(a[valid]) for a in inputs]
    sizes=(17*valid.sum(0)[np.where(valid)[1]]).tolist()
    route=logpart=benefit=harm=ZERO
    for (level,base,b,s,g),n in zip(zip(*cols),sizes):
        if b==s==g:
            continue
        r=level/base
        route+=r*(s-b)/n
        logpart+=((1+b)/(1+s)).ln()/n
        gain=(r*(g-b)+((1+b)/(1+g)).ln())/n
        benefit+=max(ZERO,gain)
        harm+=min(ZERO,gain)
    return tuple(map(float,[route,logpart,benefit,harm]))


def effects(y,v,xp,adjust):
    for row in prev.effects(y,v,xp,adjust):
        rule=row['rule']
        parts_i=parts(y,xp,adjust,rule[0]) if rule.endswith('I0') else (0.,)*4
        row.update(zip(('route','logpart','benefit','harm'),parts_i))
        yield row

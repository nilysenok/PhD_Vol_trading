"""K729. Empirical restrictions for complementary fractional powers."""
from math import gamma
import numpy as np

P=np.array([.125,.25,.375])
POWERS=np.r_[1.,P,1-P,.5]
FIELDS=['d0','d1','d2','d3','A','B','H']
EPS=1.e-10


def law_moments(name):
    x=POWERS
    r=x*(1-x)
    if name=='E':
        return np.array([gamma(1+p) for p in x])
    if name=='L':
        return np.exp(-7*r/18)
    if name=='M':
        return 3/(3+r)
    delta=dict(P=1.,N=-1.)[name]*np.log(2)
    prob=1/22.
    var=7/9-prob*(1-prob)*delta**2
    return np.exp(-r*var/2)*(1+prob*np.expm1(x*delta))/(1+prob*np.expm1(delta))**x


def outputs(m):
    if not np.isfinite(m).all() or m.min()<=0:
        raise ValueError('moments')
    a=np.log(m)
    d=(a[...,4:7]-a[...,1:4])/(1-2*P)
    return np.concatenate([a[...,:1],d,(d[...,0]-d[...,2])[...,None],
            (d[...,1]-a[...,0])[...,None],m[...,-1:]/np.sqrt(m[...,:1])],-1)


def theory():
    for k in 'ELMPN':
        sig=outputs(law_moments(k))
        if k in 'LM':
            if np.max(abs(sig[:6]))>1.e-12:
                raise ValueError('symmetric')
            sig[:6]=0
        yield dict(law=k,**dict(zip(FIELDS,sig)))


def parts(r,dates,names):
    ok=r>0.
    n=ok.sum(0)
    if len(names)!=r.shape[1] or n.min()<2 or not np.isfinite(r[ok]).all():
        raise ValueError('coverage')
    unique=np.unique(dates[ok])
    total=np.where(ok,r,0.)[...,None]**POWERS
    signed=outputs(total.sum(0)/n[:,None])
    all_drop=[]
    counts=(r==0).sum(0)
    for i,name in enumerate(names):
        cols=dates[ok[:,i],i]
        if len(np.unique(cols))!=n[i] or np.isnat(cols).any():
            raise ValueError('personal target')
        x=total[ok[:,i],i]
        # All rows except i, using disjoint sums to avoid cancellation.
        forward=np.cumsum(x,axis=0)
        backward=np.cumsum(x[::-1],axis=0)[::-1]
        q=np.zeros_like(x)
        q[1:]=forward[:-1]
        q[:-1]+=backward[1:]
        values=outputs(q/(n[i]-1))
        expanded=np.tile(signed[i],(len(unique),1))
        expanded[unique.searchsorted(cols)]=values
        all_drop.append(expanded)
        yield row(name,n[i],counts[i],signed[i],values)
    yield row('ALL',n.sum(),counts.sum(),signed.mean(0),np.mean(all_drop,axis=0))


def row(name,n,zeros,base,drop):
    ext={}
    for col,values in zip(FIELDS[4:],drop[:,4:].T):
        ext[col+'min']=values.min()
        ext[col+'max']=values.max()
    return dict(ticker=name,n=n,zeros=zeros,**dict(zip(FIELDS,base)),**ext)


def groups(r,names,axis,t):
    month=axis.astype('datetime64[M]').astype(str)
    for i,name in enumerate(names):
        for kind,keys in [('month',month),('t',t[:,i])]:
            for key in np.unique(keys):
                x=r[(keys==key)&np.isfinite(r[:,i]),i]
                y=x[x>0]
                if not len(y):
                    continue
                q=outputs((y[:,None]**POWERS).mean(0))
                yield dict(ticker=name,axis=kind,key=str(key),n=len(y),zeros=(x==0).sum(),
                           **dict(zip(FIELDS,q)))


def gates(summary,laws):
    for h,data in summary.groupby('h'):
        for law in laws:
            for field in ('A','B','H'):
                for direction in ([1] if field=='H' else [1,-1]):
                    diff=direction*(data[field]-law[field])
                    bound=direction*(data[field+('min' if direction>0 else 'max')]-law[field])
                    personal=data.ticker!='ALL'
                    index=[data.branch,data.block]
                    usable=(personal&(diff>EPS)).groupby(index).sum()>=9
                    agree=(~personal&(diff>EPS)&(bound>EPS)).groupby(index).sum()==1
                    compatible=usable&agree
                    counts={}
                    passed=True
                    for branch in ('full','T2019'):
                        flags=compatible.loc[branch]
                        q=flags.index.str.contains('Q')
                        wins=int(flags[q].sum())
                        outer=int(flags[~q].item())
                        passed=passed and outer and wins*4>=q.sum()*3
                        counts.update({branch+'_inner':wins,branch+'_outer':outer})
                    yield dict(h=h,law=law['law'],field=field,direction=direction,**counts,
                               passed=int(passed))

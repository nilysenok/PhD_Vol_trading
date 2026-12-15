"""K775. Conditional responses on measured, already mature observations."""
import numpy as np
from mpmath import mp
from .queue759 import UNIT as U,even
from .queue746 import trainmask


def ratio(y,xp):
    a,b=float(y).as_integer_ratio()
    c,d=float(xp).as_integer_ratio()
    if a<=0 or c<=0:
        raise ValueError('positive inputs')
    value=even(U*a*d,b*c)
    if value<=0:
        raise ValueError('rounded to zero')
    return value


def sample(names,s,y,v,z,xp,cut,train):
    mask=(trainmask(names,y,v) if train else (y>0))&(z[...,0]==1)
    j,i=np.where(mask)
    if not ((s[j]<v[mask])&(v[mask]<cut)).all():
        raise ValueError('calendar')
    h=np.array([ratio(a,b) for a,b in zip(y[mask],xp[mask])],dtype=object)
    return s[j],v[mask],i,z[mask],h


def sums(z,returns):
    x=z.astype(object)
    phases=x[:,8:22]
    cross=phases[:,:8]*x[:,[2,2,1,1,4,4,3,3]]
    return np.concatenate([np.ones((len(z),1),object),returns[:,None],x[:,1:5],phases,
                           phases*returns[:,None],cross],axis=1)


def dot(a,b):
    return a.real*b.real+a.imag*b.imag


def norm(z):
    return dot(z,z)


def pairwise(values):
    return [mp.mpc(int(x),int(y)) for x,y in zip(values[::2],values[1::2])]


def measure(t):
    n,total=map(int,t[:2])
    if not n:
        zero=mp.mpc(0)
        return dict(n=0,mu=0,minimum=0,phi=[zero]*7,m=[zero]*7,h=[zero]*2,T=zero,
                    gap=0,den=0,num=0,beta=0,sse=0,L=zero,J=0,I=0,C=zero,divide=0,identified=0)
    scale=n*U
    a=t[6:20]
    power=min(int(x)**2+int(y)**2 for x,y in zip(a[::2],a[1::2]))
    divide=int(4*power>=scale**2)
    phi=[v/scale for v in pairwise(a)]
    m=[v/(total*scale) for v in pairwise(t[20:34]*n-total*a)]
    c=t[34:]*n-a[:8]*t[[3,3,2,2,5,5,4,4]]
    identified=int(any(c))
    b=[v/(8*scale**2) for v in pairwise(c)]
    h=[m[j]*phi[j+1]-m[j+1]*phi[j] for j in (0,2)]
    den=sum(map(norm,b))
    num=sum(dot(u,v) for u,v in zip(b,m))
    beta=num/den if identified else mp.mpf(0)
    l=[beta*v for v in b]
    sse=sum(norm(x-y) for x,y in zip(l,m))
    def transfer(src):
        if not divide:
            return mp.mpc(0)
        return sum(src[k]*phi[4]/phi[k] for k in range(4))/4
    T=transfer(m)
    return dict(n=n,mu=mp.mpf(total)/scale,minimum=mp.sqrt(power)/scale,phi=phi,m=m,h=h,
                T=T,gap=abs(T-m[4]),den=den,num=num,beta=beta,sse=sse,L=transfer(l),
                J=mp.sqrt(sum(map(norm,m[5:]))/2),I=mp.sqrt(sum(map(norm,h))/2),C=m[4],
                divide=divide,identified=identified)


def summarize(rows,dates):
    t=rows.sum(axis=0)
    base=measure(t)
    period=dates.astype('datetime64[M]')
    months=np.unique(period)
    dev=dict.fromkeys('TCLIJ',0.)
    failed=0
    for month in months:
        sub=measure(t-rows[period==month].sum(axis=0))
        failed+=int(not (sub['divide'] and sub['identified']))
        for k in dev:
            if not sub['n'] or (k in 'TL' and not (base['divide'] and sub['divide'])):
                continue
            if k=='L' and not (base['identified'] and sub['identified']):
                continue
            dev[k]=max(dev[k],float(abs(base[k]-sub[k])))
    def pairs(v,keys):
        return {key+c:float(getattr(val,part)) for val,key in zip(v,keys)
                for c,part in [('r','real'),('i','imag')]}
    row=dict(n=base['n'],mu=float(base['mu']),minimum=float(base['minimum']))
    for k in ('m','h'):
        row.update(pairs(base[k],[k+str(j) for j in range(len(base[k]))]))
    row.update(pairs([base['T']],['t']))
    for k in ('gap','den','num','beta','sse'):
        row[k]=float(base[k])
    row.update(pairs([base['L']],['l']))
    row.update(jmag=float(base['J']),imag=float(base['I']),cmag=float(abs(base['C'])),
               divide=base['divide'],identified=base['identified'],months=len(months),failed=failed,
               **{'drop'+k:v for k,v in dev.items()})
    return base,row


def compare(a,b):
    keys='valid dotT dotC dotL dotD cross errT errC errL err0'.split()
    if not all(x['divide'] and x['identified'] for x in (a,b)):
        return dict.fromkeys(keys,0)
    target=b['C']
    dots=[dot(a[k],target) for k in 'TCL']
    dots.append(sum(dot(u,v) for u,v in zip(a['m'][5:],b['m'][5:]))/2)
    cross=sum(norm(p['m'][j]*q['phi'][j+1]-q['m'][j+1]*p['phi'][j])
              for p,q in ((a,b),(b,a)) for j in (0,2))/4
    err=[norm(a[k]-target) for k in 'TCL']+[norm(target)]
    return dict(zip(keys,[1,*map(float,dots),float(cross),*map(float,err)]))

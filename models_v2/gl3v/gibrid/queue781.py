"""K784. Directed products with joint date and issuer omissions."""
import numpy as np


def sign(x):
    return int(x>0)-int(x<0)


def numerators(w):
    # Row #0 is intact. Row #i+1 excludes issuer i, diagonal L_i unused.
    m=len(w)
    cols=w.sum(axis=0)
    rows=w.sum(axis=1)
    diag=w.diagonal()
    tr=sum(diag)
    s=sum(cols)
    r=np.empty((m+1,m+2),object)
    r[0,:2]=s-tr,m*tr-s
    r[0,2:]=rows-cols
    sub=s-cols-rows+diag
    r[1:,0]=sub-(tr-diag)
    r[1:,1]=(m-1)*(tr-diag)-sub
    r[1:,2:]=rows-cols+w-w.T
    np.fill_diagonal(r[1:,2:],0)
    assert (r[:,2:].sum(axis=1)==0).all()
    return r


def matrices(a,b,base,last):
    a,b=np.asarray(a,object),np.asarray(b,object)
    n,m=a.shape
    if b.shape!=a.shape or len(base)!=n or len(last)!=n or not np.all(base<last):
        raise ValueError('bad pair')
    raw=a.T@b
    u,v=a.sum(0),b.sum(0)
    yield n,raw,n*raw-np.outer(u,v)
    for day in np.union1d(base,last):
        drop=(base==day)|(last==day)
        nr=n-int(drop.sum())
        ac,bc=a[drop],b[drop]
        prod=raw-ac.T@bc
        yield nr,prod,nr*prod-np.outer(u-ac.sum(0),v-bc.sum(0))


def calculate(a,b,base,last,names):
    it=matrices(a,b,base,last)
    n,r,c=next(it)
    raw=numerators(r)[0]
    x=numerators(c)
    failures=np.zeros_like(x,dtype=np.int64)
    size=0
    low=n
    for nr,_,sm in it:
        size+=1
        low=min(low,nr)
        failures+=(numerators(sm)*x[0]<=0) if nr>=2 else 1
    main,detail=[],[]
    for k,key in enumerate(['X','I']+list(names)):
        tot=miss=0
        for j,name in enumerate(names,1):
            if k==j+1:
                continue
            wrong=failures[j,k]
            miss+=int(x[0,k]*x[j,k]<=0 or n<2)
            tot+=wrong
            detail.append(dict(channel=key,omit=name,C=x[j,k],TJ=wrong))
        t=failures[0,k]
        z=sign(x[0,k]) if n>=2 and not(t or tot or miss) else 0
        main.append(dict(channel=key,n=n,days=size,R=raw[k],C=x[0,k],T=t,
                         min_n=low if size else 0,J=miss,TJ=tot,Z=z))
    return main,detail

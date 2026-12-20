"""934–983. Stated gradient step in the space of log corrections."""
import numpy as np


def design(x):
    rv,B,C,P,neg,K,Q,V,A,T,U,S1,S2,O,Z,ready=[x[f'z{i}'] for i in range(16)]
    mask=ready>0
    S=neg-.5

    def mean(z):
        return np.where(mask,z,0).sum(axis=1,keepdims=True)/np.maximum(1,mask.sum(axis=1,keepdims=True))

    def local(z):
        return z-mean(z)

    def logratio(y,z):
        return np.log(np.divide(y,z,where=mask,out=np.ones_like(y)))

    a=logratio(x['XP'],x['L_J'])
    m,b=mean(a),local(a)
    w=logratio(x['r5'],x['r22'])
    j=logratio(rv,x['r5'])
    u=logratio(x['r22'],x['L_J'])
    l=logratio(rv,x['lag'])
    pre=x['pre']
    age=x['age']
    L=(B,C,P,S)
    G=(*L,O)
    R=(*G,T,U)
    base=(j,w,u)
    both=(m,b,j,w,u,T,U,O)
    market=(mean(j),local(j),mean(w),local(w))
    sets=[
        (B,), (C,P), L, G, R, (*G,S1,S2), (*L,T,U), (*G,Z),
        (*R,T*j,U*j), (*R,T*S,U*S),
        (K,Q),(Q,C,Q*C),(V,A),(S,V,S*V),(K,S,K*S),(B,S,B*S),(A,T,A*T),
        (Q,O,Q*O),(B,K,Q,V,A),(*R,K,Q,V,A),
        base, (*base,pre),(*base,(j-pre)*A),(l,pre,l*pre),(j,abs(j),w,abs(w)),
        (*base,j*Q,w*Q),(*base,j*B,w*B),(*base,j*S,w*S),(*base,j*T,w*T,j*U,w*U),
        (*base,O,T,U),
        market,(mean(B),local(B),mean(S),local(S)),(mean(T),local(T),mean(U),local(U)),
        (mean(O),local(O),mean(Q),local(Q)),(mean(V),local(V),mean(A),local(A)),
        (mean(j),local(j),mean(j)*local(S),mean(j)*local(T)),(mean(V)*V,mean(S)*S,mean(B)*B),
        (mean(j),mean(abs(j)),mean(w),mean(Q),mean(B)),(age,C,age*B,age*V),(m,b,m*mean(j),b*local(j)),
        R,R,base,(m,b),(a,T,U,O),market,(B,K,Q,V,A),both,both,both
    ]
    for row in sets:
        yield np.stack([np.broadcast_to(z,rv.shape) for z in row],axis=2)


def solve(x,y):
    norm=np.sqrt((x*x).mean(0)+1e-6)
    d=x/norm
    g=np.einsum('ij,i->j',d,y-1)
    mat=np.einsum('ij,ik,i->jk',d,d,y)
    return np.linalg.solve(mat+170*np.eye(len(g)),g)/norm


def issue(x,s,h,history):
    f=x['L_J']
    out=np.broadcast_to(f,(50,*f.shape)).copy()
    if not history:
        return out
    train=[]
    r=[]
    for past,_,y in history:
        valid=(past['z15']>0)&(y>0)
        train.append([z[valid] for z in design(past)])
        r.append(y[valid]/past['L_J'][valid])
    response=np.concatenate(r)
    if not len(response):
        return out
    ok=x['z15']>0
    n=ok.sum(1,keepdims=True)
    for i,(z,v) in enumerate(zip(design(x),zip(*train))):
        coef=solve(np.concatenate(v),response)
        c=np.clip((z*coef).sum(-1),-np.log(2),np.log(2))
        pred=f*np.exp(c)
        number=i+934
        if number>=974 and number!=982:
            g=np.where(ok,np.exp(-c),0.).sum(1,keepdims=True)/np.maximum(n,1)
            g=np.where(n>0,g,1.)
            pred=f/g if number in (975,983) else pred*g
        out[i,ok]=pred[ok]
    return out

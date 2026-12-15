"""K804. Balance the odd part of the transfer price at issuance."""
import numpy as np

RULES='ACJTL'
CHECKS={'A':'','C':'JA','J':'','T':'LA','L':''}
H=(1,5,22)
EPS=1.e-12


def actions(panel,h):
    if not (panel.ndim==3 and panel.shape[1:]==(17,4)
            and np.isfinite(panel).all() and (panel>0).all()):
        raise ValueError('input or coverage')
    b=panel[:,:,0]
    x=panel[:,:,1+H.index(h)]
    a1,a5,a22=[(f-b)/(f+b) for f in panel.transpose(2,0,1)[1:]]
    a={1:a1,5:a5,22:a22}[h]
    l={1:a*a,5:a*(a1-a5),22:-a*a}[h]*.5
    z=np.stack([abs(a),a*(a.sum(1,keepdims=True)-a)/16,
                -a*a/16,a*(a1-a22)*.5,l],2)
    M=np.maximum(b,x)
    t=abs(x-b)/M
    m=np.minimum(b,x)/M
    w=(np.arctanh(2*t/(3+t))*abs(a))[:,:,None]
    total=w.sum(1,keepdims=True)
    mid=(w*z).sum(1,keepdims=True)/np.where(total==0,1,total)
    price=w*(z-mid)*.5
    target=np.stack([price,-price,w*z*.5],3)
    r=np.tanh(target)/np.where(t==0,1,t)[:,:,None,None]
    u=2*r/(1+np.sqrt(1+4*m[:,:,None,None]*r*r))
    d=u*(np.sign(x-b)/M)[:,:,None,None]
    actual=np.arctanh(x[:,:,None,None]*d)-np.arctanh(b[:,:,None,None]*d)
    error=abs(actual-target).max(axis=(0,1,3))
    balance=abs(actual[:,:,:,:2].sum(1)).max(axis=(0,2))
    assert abs(u).max()<=.5+EPS and max(error.max(),balance.max())<1.e-11
    return d,actual,balance,error


def support(M,data):
    d,actual,balance,error=data
    steps=M[:,:,None,None]*d
    for j,k in enumerate(RULES):
        p,n,r=steps[:,:,j].transpose(2,0,1)
        used=abs(p)>EPS
        days=int(used.any(1).sum())
        names=int(used.any(0).sum())
        distinct=int((abs(p-r)>EPS).any(0).sum())
        rivals=[int((abs(p-steps[:,:,RULES.index(q),0])>EPS).any(0).sum())
                for q in CHECKS[k]]
        ok=days>=22 and names==17 and min([distinct]+rivals)>=9
        yield dict(signal=k,days=days,names=names,distinct=distinct,
                   pair=rivals[0] if rivals else -1,amplitude=rivals[1] if rivals else -1,
                   balance=balance[j],error=error[j],active=int(ok))


def moments(y,B,X,d,H):
    ok=y>0
    assert (ok.any(0)).all()
    assert all(np.isfinite(a).all() for a in (H,d,B,X,y[ok]))
    w=np.broadcast_to(1/(17*ok.sum(0)),y.shape)[ok]
    values=dict(all_h=H.mean(),valid_h=H[ok].mean(),weight_h=np.sum(w*H[ok]),
                adverse=int((H < -EPS).sum()))
    for name,f in [('B',B),('X',X)]:
        u=f[ok]*d[ok]
        values['odd_'+name]=np.sum(w*(np.arctanh(u)-y[ok]*d[ok]))
        values['cost_'+name]=np.sum(w*(-.5*np.log1p(-u**2)))
    assert abs(values['odd_X']-values['odd_B']-values['weight_h'])<1.e-11
    return values

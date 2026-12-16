"""K820. Geometry of earlier decisions. No new forecasts."""
import numpy as np
from .queue815 import boundary


def concentration(v,h):
    if not h.sum():
        return dict(eff=0.,share=0.)
    dates,ix=np.unique(v,return_inverse=True)
    bydate=np.bincount(ix.ravel(),weights=h)
    shares=bydate/bydate.sum()
    return dict(eff=1./(shares*shares).sum(),share=shares.max())


def project(x,z,rho):
    root=np.sqrt(rho)
    beta=np.linalg.lstsq(root[:,None]*z,root*x,rcond=1.e-12)[0]
    u=np.einsum('ij,j->i',z,beta)
    e=x-u
    def score(a):
        return ((rho-1)*a).sum()
    def energy(a):
        return (rho*a*a).sum()
    tol=1.e-9*(1+abs(score(x))+energy(x))
    assert abs(score(x)-score(u)-score(e))<=tol
    assert abs(energy(x)-energy(u)-energy(e))<=tol
    return score(x),score(e),energy(e)


def training(v,x,z,rho,gamma,mean):
    assert (rho>0).all() and np.isfinite(rho).all()
    assert len(v)==len(np.unique(v))
    weight=rho*np.exp(-gamma*x)
    lhs=(x*(weight-1)).sum()
    assert abs(lhs-44*gamma+22*mean)<=1.e-9*(1+abs(lhs))
    h=rho*x*x
    h0=h.sum()
    h1=(weight*x*x).sum()
    lam=44-22/17
    g,part,q=project(x,z,rho)
    return dict(rows=len(v),gamma=gamma,H0=h0,H1=h1,shrink0=lam/(lam+h0),
                shrink1=lam/(lam+h1),**concentration(v,h),fresh=q/h0 if h0 else 0.,
                score=g,part=part,direction=gamma*part,total=gamma*g),h


def distance(b,x,f,new,z0,z1):
    h=boundary(b,x)
    old=(x-b)*(f-h)<0.
    now=(x-b)*(new-h)<0.
    np.testing.assert_array_equal(z0,np.where(old,b,x))
    np.testing.assert_array_equal(z1,np.where(now,b,x))
    a=np.log1p((h-f)/f)
    step=np.log1p((new-f)/f)
    equal=b==x
    tie=~equal&(a==0)
    live=~equal&~tie
    still=live&(step==0)
    away=live&(a*step<0)
    toward=live&(a*step>0)
    assert np.all(sum(k.astype(int) for k in (equal,tie,still,away,toward))==1)
    assert not ((old!=now)&(away|still|equal)).any()
    ratio=a[toward]/step[toward]
    return dict(n=len(a),equal=equal.sum(),tie=tie.sum(),still=still.sum(),
                away=away.sum(),toward=toward.sum(),first=ratio.min(initial=np.inf) if len(ratio) else 0.,
                hit=(ratio<=1).sum()),now&~old,old&~now


def outcome(y,b,x,f,new,z0,z1):
    stats,to_b,to_x=distance(b,x,f,new,z0,z1)
    adv=y*(1/b-1/x)-np.log1p((x-b)/b)
    gains=np.where(to_b,-adv,np.where(to_x,adv,0.))/(17*len(y))
    return dict(**stats,toB=to_b.sum(),toX=to_x.sum(),gainB=gains[to_b].sum(),
                gainX=gains[to_x].sum(),positive=gains.clip(min=0).sum(),harm=-gains.clip(max=0).sum())


def combine(personal,dates,energies):
    fields='rows H0 H1 direction total n equal tie still away toward hit toB toX gainB gainX positive harm'
    line={k:sum(a[k] for a in personal) for k in fields.split()}
    line['first']=min((a['first'] for a in personal if a['first']>0),default=0.)
    line.update(concentration(dates,energies))
    line['fresh']=sum(a['fresh']*a['H0'] for a in personal)/line['H0'] if line['H0'] else 0.
    for k in ('shrink0','shrink1'):
        line[k]=np.median([a[k] for a in personal])
    return dict(**line,S=int(line['shrink0']>.5),A=int(line['fresh']<=.5),
                D=int(line['toward']>0 and line['toB']+line['toX']==0))

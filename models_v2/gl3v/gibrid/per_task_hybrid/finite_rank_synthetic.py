"""Bounded V2 proof on invented snapshots; no optimizer/source/production API."""
import numpy as np


def prediction(s,ds,groups,alpha,decay,kappa,phi):
    n,_,m=s.shape;v=np.zeros_like(s);dv=np.zeros_like(s)
    for k in range(n):
        c=s[k,0,0]
        if c:
            v[k]=s[k]/c;dv[k]=(ds[k]-v[k]*ds[k,0,0])/c
    t=np.zeros((2,m));dt=np.zeros_like(t)
    for k,g in enumerate(groups):t+=kappa[g]*v[k];dt+=kappa[g]*dv[k]
    x=alpha*phi;den=1+np.sum(x*t[0]);mu=(1+np.sum(x*t[1]))/den
    gradient=np.r_[phi*(t[1]-mu*t[0])/den,np.sum(x*(dt[1]-mu*dt[0]))/den,np.zeros(4)]
    for k,g in enumerate(groups):gradient[m+1+g]+=np.sum(x*(v[k,1]-mu*v[k,0]))/den
    return mu,gradient


def literal(rows,day,groups,alpha,decay,kappa,phi):
    m=len(alpha);s=np.zeros((len(groups),2,m));ds=np.zeros_like(s)
    for target,receipt,k,basis,ratio in rows:
        if target>=day or receipt>2*day+1:continue
        age=day-target;w=np.exp(-decay*age);term=w*np.array([basis,basis*ratio])
        s[k]+=term;ds[k]-=age*term
    return prediction(s,ds,groups,alpha,decay,kappa,phi)


def streamed(rows,days,groups,alpha,decay,kappa,phis):
    m=len(alpha);s=np.zeros((len(groups),2,m));ds=np.zeros_like(s);last=np.zeros(len(groups))
    events=sorted((max(receipt,2*(target+1)),i) for i,(target,receipt,*_) in enumerate(rows))
    cursor=0;out=[]
    def advance(k,day):
        age=day-last[k];factor=np.exp(-decay*age)
        ds[k]=factor*(ds[k]-age*s[k]);s[k]*=factor;last[k]=day
    for day,phi in zip(days,phis):
        while cursor<len(events) and events[cursor][0]<=2*day+1:
            _,i=events[cursor];target,receipt,k,basis,ratio=rows[i];advance(k,day)
            age=day-target;term=np.exp(-decay*age)*np.array([basis,basis*ratio])
            s[k]+=term;ds[k]-=age*term;cursor+=1
        for k in range(len(groups)):advance(k,day)
        out.append(prediction(s,ds,groups,alpha,decay,kappa,phi))
    return out


def simplex(x):
    ordered=np.sort(x)[::-1];c=np.cumsum(ordered)-1;index=np.arange(1,len(x)+1)
    active=np.flatnonzero(ordered-c/index>0)[-1];return np.maximum(x-c[active]/(active+1),0.)


def issued_basis(x,past):
    if not len(past):return None # UNKNOWN is not a known-zero scale.
    scale=np.sqrt(np.mean(np.asarray(past)**2,axis=0));z=np.divide(x,scale,out=np.zeros_like(x),where=scale>0)
    return np.r_[1.,np.maximum(z,0)/(1+abs(z)),np.maximum(-z,0)/(1+abs(z))]


def main():
    rng=np.random.default_rng(42);groups=np.array([0,1,2,3,3]);m=3
    rows=[]
    for t in range(18):
        k=t%5;basis=issued_basis(rng.uniform(-2,2,1),[np.ones(1)]);r=.7+rng.uniform()
        rows.append((t,2*(t+1)+(7 if t%4==0 else 0),k,basis,r))
    days=list(range(1,27));phis=np.array([issued_basis(rng.uniform(-2,2,1),[np.ones(1)]) for _ in days])
    alpha=np.array([1.,.2,.3]);kappa=np.array([.1,.2,.3,.4]);decay=.17
    stream=streamed(rows,days,groups,alpha,decay,kappa,phis);worst=0.
    for day,phi,(mu,g) in zip(days,phis,stream):
        ref,rg=literal(rows,day,groups,alpha,decay,kappa,phi)
        assert np.isclose(mu,ref,rtol=1e-13,atol=1e-13)
        worst=max(worst,float(np.max(abs(g-rg))));assert np.allclose(g,rg,rtol=1e-12,atol=1e-12)
    day,phi=days[-1],phis[-1];mu,g=stream[-1];step=1e-5;errors=[]
    theta=np.r_[alpha,decay,kappa]
    for j in range(len(theta)):
        shift=np.zeros_like(theta);shift[j]=step
        def value(t):return literal(rows,day,groups,t[:m],t[m],t[m+1:],phi)[0]
        errors.append(abs((value(theta+shift)-value(theta-shift))/(2*step)-g[j]))
    assert max(errors)<2e-8
    # Previously unavailable receipt can be outer-mature while inner poison is invisible.
    poison=list(rows);t,receipt,k,basis,r=poison[0];poison[0]=(t,receipt,k,basis,999.)
    early=[d for d in days if 2*d+1<receipt]
    for d in early:assert literal(rows,d,groups,alpha,decay,kappa,phis[d-1])[0]==literal(poison,d,groups,alpha,decay,kappa,phis[d-1])[0]
    assert literal([(5,10,0,np.ones(m),9.)],5,groups,alpha,decay,kappa,np.ones(m))[0]==1 # target==origin excluded.
    # Peer-only discovery at canonical positive start: expected tangent loss gradient.
    toy=[(0,2,0,np.ones(1),1.),(0,2,1,np.ones(1),2.)];u=np.ones(4)/4
    mean,gradient=literal(toy,2,np.array([0,1]),np.ones(1),0.,u,np.ones(1))
    tangent=(mean-2)/(mean*mean)*(gradient[3]-gradient[2])
    assert np.isclose(mean,7/6) and np.isclose(tangent,-20/49)
    zero,zg=literal(toy,2,np.array([0,1]),np.zeros(1),0.,np.array([1.,0.,0.,0.]),np.ones(1))
    assert zero==1 and not zg.any() # Own r1, peer-only signal: old all-zero data-gradient trap.
    losses=np.array([1.,2.,4.]);penalty=.75
    assert np.isclose((losses.sum()+penalty)/len(losses),losses.mean()+penalty/len(losses))
    assert not np.allclose(simplex(u-np.array([0.,-1.,0.,0.])),u)
    assert np.allclose(simplex(u-np.ones(4)*3),u)
    assert issued_basis(np.ones(1),[]) is None
    assert np.array_equal(issued_basis(np.ones(1),[np.zeros(1)]),[1.,0.,0.])
    # No mechanical fade from cumulative history length; stale task mass is retained.
    const=[]
    for n in (5,40,120):
        bank=[(t,2*(t+1),0,np.ones(1),2.) for t in range(n)]
        a=literal(bank,n+1,np.array([0]),np.ones(1),.2,u,np.ones(1))[0]
        b=literal(bank,n+50,np.array([0]),np.ones(1),.2,u,np.ones(1))[0]
        assert np.isclose(a,1.2) and np.isclose(a,b);const.append(a)
        assert abs(literal(bank,n+1,np.array([0]),np.ones(1),.2,u,np.ones(1))[1][1])<1e-12
    print(dict(passed=True,stream_gradient_max_abs=worst,FD_max_abs=max(errors),
        peer_tangent=tangent,constant_flow=const,source_reads=0,optimizer_runs=0))


if __name__=='__main__':main()

"""Pure algebra for prospective839. No history, source, optimizer or model fit."""
from pathlib import Path
import json
import sys
import numpy as np


def helmert(m):
    h=np.zeros((m,m-1))
    for k in range(1,m):
        h[:k,k-1]=1/np.sqrt(k*(k+1))
        h[k,k-1]=-k/np.sqrt(k*(k+1))
    return h


def design(z,c,q,h):
    n,m,_=z.shape;r=m-1
    x=np.zeros((n*m,9*m));mu=q.mean(0);nu=c.mean(0)
    a=3*m;k=a+r;d=k+3*r;shared=d+2*r
    for i in range(m):
        x[i::m,3*i:3*i+3]=z[:,i]
        x[i::m,a:k]=h[i]
        x[i::m,k:d]=np.einsum('r,tj->trj',h[i],c-nu).reshape(n,3*r)
        x[i::m,d:shared]=np.einsum('r,tj->trj',h[i],(q-mu)/2).reshape(n,2*r)
    x[:,shared]=1
    x[:,shared+1:shared+4]=np.repeat(c,m,axis=0)
    x[:,shared+4:]=np.repeat(q,m,axis=0)
    return x,(a,k,d,shared)


def objective(x,rho,w,pen,b):
    b0=np.einsum('ij,j->i',x,b);u=rho*np.exp(-b0)
    return ((w*(u+b0)).sum()+.5*(pen*b*b).sum(),
            np.einsum('ij,i->j',x,w*(1-u))+pen*b,
            np.einsum('ij,ik,i->jk',x,x,w*u)+np.diag(pen))


def rank_gate(nuisance,interaction,weights):
    wi=np.sqrt(weights)[:,None]*nuisance
    wd=np.sqrt(weights)[:,None]*interaction
    if not np.isfinite(wi).all() or not np.isfinite(wd).all():
        raise ValueError('invalid rank input')
    augmented=np.concatenate((wi,wd),axis=1)
    singular_aug=np.linalg.svd(augmented,compute_uv=False)
    reference=float(singular_aug[0])
    if reference<=0:raise ValueError('zero reference scale')
    tolerance=1e-12*reference
    u,singular_i,_=np.linalg.svd(wi,full_matrices=False)
    u=u[:,singular_i>tolerance]
    projection=np.einsum('nr,rp->np',u,np.einsum('nr,np->rp',u,wd))
    singular_r=np.linalg.svd(wd-projection,compute_uv=False)
    rank=int((singular_r>tolerance).sum())
    return dict(passed=rank==interaction.shape[1],rank=rank,
                required_rank=interaction.shape[1],reference=reference,tolerance=tolerance,
                nuisance_rank=int((singular_i>tolerance).sum()),
                augmented_rank=int((singular_aug>tolerance).sum()),
                nuisance_singular_values=singular_i.tolist(),
                augmented_singular_values=singular_aug.tolist(),
                residual_singular_values=singular_r.tolist())


def main():
    rng=np.random.default_rng(839);m=9;n=24;r=m-1
    h=helmert(m)
    np.testing.assert_allclose(np.einsum('ir,is->rs',h,h),np.eye(r),atol=1e-14)
    np.testing.assert_allclose(h.sum(0),0,atol=1e-14)
    eta=rng.normal(0,.1,r);xi=rng.normal(0,.1,(r,3));theta=rng.normal(0,.1,(r,2))
    delta=np.einsum('ir,rj->ij',h,theta)
    kappa=np.einsum('ir,rj->ij',h,xi)
    np.testing.assert_allclose(delta.sum(0),0,atol=1e-14)
    np.testing.assert_allclose((delta*delta).sum(),(theta*theta).sum(),atol=1e-14)
    rotation=np.linalg.qr(rng.normal(size=(r,r)))[0]
    h2=np.einsum('ir,rs->is',h,rotation)
    theta2=np.einsum('sr,sj->rj',rotation,theta)
    np.testing.assert_allclose(np.einsum('ir,rj->ij',h2,theta2),delta,atol=1e-14)
    perm=rng.permutation(m)
    projected=np.einsum('ir,ij->rj',h,delta[perm])
    np.testing.assert_allclose(np.einsum('ir,rj->ij',h,projected),delta[perm],atol=1e-14)
    mu=rng.uniform(-1,1,(m,2));q=np.array([.4,-.1]);q0=np.array([-.2,.3])
    base=rng.normal(0,.3,m)
    s=base+np.einsum('ij,ij->i',delta,q-mu)/2
    k=base+np.einsum('ij,ij->i',delta,q0-mu)/2
    action=np.einsum('ij,j->i',delta,q-q0)/2
    np.testing.assert_allclose(s-k,action,atol=1e-14)
    np.testing.assert_allclose(action.sum(),0,atol=1e-14)
    np.testing.assert_allclose(np.exp((s-k).mean()),1,atol=1e-14)
    assert abs((s-k)[1:].sum())>1e-6
    assert abs(np.exp(s).sum()-np.exp(k).sum())>1e-6
    cap_action=np.clip(np.array([1.4,-.6,.4]),-.5,.5)-np.array([.4,.4,.4])
    assert abs(cap_action.sum())>.5
    z=rng.uniform(-1,1,(n,m,3));c=rng.uniform(0,1,(n,3));q=rng.uniform(-1,1,(n,2))
    x,(_,ki,di,shared)=design(z,c,q,h)
    assert x.shape==(n*m,9*m) and np.linalg.matrix_rank(x,tol=1e-10)==9*m
    pen=np.r_[np.full(shared,22/17),np.full(6,22.)]
    b=rng.normal(0,.03,9*m);rho=np.exp(rng.normal(0,.1,n*m));w=np.full(n*m,1/17)
    _,g,hess=objective(x,rho,w,pen,b)
    eps=1e-5;eye=np.eye(len(b))
    fd=np.array([(objective(x,rho,w,pen,b+eps*e)[0]-objective(x,rho,w,pen,b-eps*e)[0])/(2*eps) for e in eye])
    hd=np.stack([(objective(x,rho,w,pen,b+eps*e)[1]-objective(x,rho,w,pen,b-eps*e)[1])/(2*eps) for e in eye],axis=1)
    assert abs(fd-g).max()<1e-8 and abs(hd-hess).max()<1e-8
    assert np.linalg.eigvalsh(hess).min()>=22/17-1e-12
    constant,_=design(z,c,np.tile([.2,-.4],(n,1)),h)
    np.testing.assert_allclose(constant[:,di:shared],0,atol=1e-14)
    confounded,_=design(z,c,2*c[:,:2]-1,h)
    for i in range(r):
        for j in range(2):
            np.testing.assert_allclose(confounded[:,di+2*i+j],confounded[:,ki+3*i+j],atol=1e-14)
    nuisance=np.r_[np.arange(di),np.arange(shared,9*m)]
    genuine=rank_gate(x[:,nuisance],x[:,di:shared],w)
    assert genuine['passed'] and genuine['rank']==2*r
    bad=rank_gate(confounded[:,nuisance],confounded[:,di:shared],w)
    singular=np.array(bad['residual_singular_values'])
    naive=int((singular>1e-12*singular.max()).sum())
    assert naive>0 and bad['rank']==0 and not bad['passed']
    const_rank=rank_gate(constant[:,nuisance],constant[:,di:shared],w)
    assert const_rank['rank']==0
    literal_c=np.zeros((n*m,3*m+6))
    for i in range(m):literal_c[i::m,3*i:3*i+3]=z[:,i]
    literal_c[:,3*m]=1
    literal_c[:,3*m+1:3*m+4]=np.repeat(c,m,axis=0)
    literal_c[:,3*m+4:]=np.repeat(q,m,axis=0)
    np.testing.assert_array_equal(np.concatenate((x[:,:3*m],x[:,shared:]),axis=1),literal_c)
    result=dict(passed=True,scope='PURE_MATH_ONLY_NOT_ALGORITHM_ADMISSION',
                historical_values_read=0,optimizer_or_fit_executed=False,
                active_names=m,full_parameters=9*m,matched_control_parameters=7*m+2,
                gradient_max_error=float(abs(fd-g).max()),hessian_max_error=float(abs(hd-hess).max()),
                matched_private_calendar=True,structural_zero_sum_before_cap_only=True,
                rank_scale='sigma_max_weighted_augmented_before_projection',
                confounded_naive_residual_relative_rank=naive,
                confounded_fixed_reference_rank=bad['rank'],
                confounded_residual_sigma_max=float(singular.max()),
                confounded_reference_scale=bad['reference'],
                confounded_tolerance=bad['tolerance'],literal_common_design_matches_R1=True)
    path=Path(__file__).with_name('pure_validation.json')
    if '--check' in sys.argv:assert json.loads(path.read_text())==result
    else:path.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print('PASS prospective839 pure math; no source/model history, optimizer, fit or quality')


if __name__=='__main__':main()

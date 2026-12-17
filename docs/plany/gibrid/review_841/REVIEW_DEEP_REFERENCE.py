"""Independent target-free richer-H reference and invented score counterexample."""
from fractions import Fraction
import math
import numpy as np


def knots(x,w,k):
    ordered=sorted(zip(x,w),key=lambda r:r[0]);total=sum(w,Fraction());middle=[]
    for j in range(1,k+1):
        running=Fraction()
        for value,mass in ordered:
            running+=mass
            if running>=total*Fraction(j,k+1):middle.append(value);break
    result=np.array([ordered[0][0],*middle,ordered[-1][0]])
    if not (np.diff(result)>0).all():raise ValueError('TIED_RICHER_KNOTS_UNAVAILABLE')
    return result


def basis(x,k):
    x=np.asarray(x);span=k[-1]-k[0]
    def d(j):return (np.maximum(x-k[j],0.)**3-np.maximum(x-k[-1],0.)**3)/(k[-1]-k[j])
    return np.column_stack([x]+[(d(j)-d(len(k)-2))/span**2 for j in range(len(k)-2)])


def level(c,p):return np.column_stack((p,(c[:,:,None]*p[:,None,:]).reshape(len(p),-1)))


def project(x,h,w,tau):
    a=x*np.sqrt(w)[:,None];b=h*np.sqrt(w)[:,None]
    u,s,vt=np.linalg.svd(a,full_matrices=False);keep=s>tau
    coefficient=np.einsum('ij,jk->ik',vt[keep].T/s[keep],
        np.einsum('ji,jk->ik',u[:,keep],b,optimize=False),optimize=False)
    return coefficient,h-np.einsum('ij,jk->ik',x,coefficient,optimize=False)


def check():
    rng=np.random.default_rng(1841);days,m=80,9
    raw=rng.normal(size=days);c0=rng.normal(size=(days,4));mass=[Fraction(1)]*days
    x=raw-raw.mean();c=c0-c0.mean(0);k2,k5=knots(x,mass,2),knots(x,mass,5)
    np.testing.assert_array_equal(k2[[1,2]],k5[[2,4]])
    p2,p5=basis(x,k2),basis(x,k5);p2-=p2.mean(0);p5-=p5.mean(0)
    l,h=level(c,p2),level(c,p5);assert l.shape==(days,15) and h.shape==(days,30)
    index=np.tile(np.arange(m),days);z=rng.normal(size=(days*m,3));private=np.zeros((days*m,3*m))
    for row,i in enumerate(index):private[row,3*i:3*i+3]=z[row]
    rows=np.repeat(np.arange(days),m)
    xl=np.column_stack((private,np.ones(len(rows)),c[rows],l[rows]));H=h[rows]
    shape=rng.normal(size=days)[rows];xs=np.column_stack((xl,shape));w=np.full(len(rows),1/17)
    tau=1e-12*np.linalg.svd(xs*np.sqrt(w)[:,None],compute_uv=False)[0]
    coefficient,residual=project(xl,H,w,tau)
    rank=int((np.linalg.svd(residual*np.sqrt(w)[:,None],compute_uv=False)>tau).sum())
    assert rank==15
    np.testing.assert_allclose(np.einsum('ji,j,jk->ik',xl,w,residual,optimize=False),0,atol=1e-10,rtol=0)
    # The new15 directions are not30 independent signals or a nominal test.
    coef,_=project(H,l[rows],w,tau)
    np.testing.assert_allclose(np.einsum('ij,jk->ik',H,coef,optimize=False),l[rows],atol=1e-11,rtol=0)
    # A feature-known subset can expose constant calibration/cap error in H score.
    qrows=np.repeat(np.arange(days),17);qindex=np.tile(np.arange(17),days)
    qprivate=np.zeros((len(qrows),3*m));active=qindex<m
    for row in np.flatnonzero(active):qprivate[row,3*qindex[row]:3*qindex[row]+3]=rng.normal(size=3)
    qxl=np.column_stack((qprivate,np.ones(len(qrows)),c[qrows],l[qrows]))
    qresidual=h[qrows]-np.einsum('ij,jk->ik',qxl,coefficient,optimize=False)
    evaluation=np.full(len(qrows),1/(17*days));defined=x[qrows]>0
    assert abs(math.fsum(evaluation)-1)<1e-14
    coverage=math.fsum(evaluation[defined])
    moment=np.array([math.fsum(evaluation[defined]*qresidual[defined,j]*(-.2)) for j in range(30)])
    assert 0<coverage<1 and np.linalg.norm(moment)>1e-6
    zero=np.array([math.fsum(evaluation[defined]*qresidual[defined,j]*0.) for j in range(30)])
    np.testing.assert_array_equal(zero,0)
    try:knots(np.zeros(days),mass,5)
    except ValueError:pass
    else:raise AssertionError('TIED_H_WAS_ADAPTED')
    return dict(passed=True,nominal_H_columns=30,new_residual_rank=rank,original_tau_reused=True,
        exact_quantile_nesting=True,constant_calibration_with_feature_selection_can_trigger_moment=True,
        coverage_not_renormalized=coverage,actual_source_reads=0,actual_HEAD_reads=0,actual_Y_reads=0,
        model_fits=0,new_candidates=0)


if __name__=='__main__':print(check())

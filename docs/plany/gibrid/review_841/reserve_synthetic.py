"""Independent 841 algebra/gradients/ranks on invented arrays; no optimizer."""
from decimal import Decimal,localcontext
import math
from fractions import Fraction
import numpy as np
from . import reserve_basis as B,reserve_geometry as G,reserve_objective as O

def check():
    with localcontext() as ctx:
        ctx.prec=7;low=B.ratio_identity(Decimal('3'),Decimal('1'))
    with localcontext() as ctx:
        ctx.prec=40;high=B.ratio_identity(Decimal('3.00'),Decimal('1.000'))
    assert low==high==(1,3)
    near=B.ratio_identity(Decimal(3),Decimal('1.000000000000000000000000000000000000000000000000001'))
    assert near!=low
    np.testing.assert_array_equal(B.weighted_left_knots(range(6),[Fraction(1,17)]*6),[0,1,3,5])
    knots=np.array([-1.3,-.4,.5,1.8]);jb=B.roughness(knots)
    np.testing.assert_allclose(jb,B.polynomial_roughness(knots),rtol=1e-14,atol=1e-14)
    np.testing.assert_allclose(B.basis([-3.,-2.,3.,4.],knots,second=True),0,atol=1e-14)
    assert np.linalg.eigvalsh(jb).min()>=-1e-14 and not jb[0].any()
    try:B.basis([0],[0,0,1,2])
    except ValueError:pass
    else:raise AssertionError('adaptive tied-knot acceptance')
    active=(0,2,5);index=np.concatenate([np.full(n,i) for i,n in zip(active,(36,32,28))]);origin=np.concatenate([np.arange(n) for n in (36,32,28)])
    w,dates,a=G.measure(index,origin,active)
    for i in active:np.testing.assert_allclose(w[index==i].sum(),36/17,atol=1e-14)
    center=lambda f:sum(a[:,None]*f)/sum(a)
    ell=np.sin(dates*.31)+dates*.03;u=np.cos(dates*.73);x=ell-sum(a*ell)/sum(a);u-=sum(a*u)/sum(a)
    c=np.column_stack((dates%3/21,dates/(5*365.25),np.sin(dates*.27),np.cos(dates*.27)));c-=center(c)
    exact_a=[sum(Fraction(36,17*n) for n in (36,32,28) if s<n) for s in dates]
    knots=B.weighted_left_knots(x,exact_a)
    p=B.basis(x,knots);p-=center(p)
    q=np.column_stack((p,np.array([np.outer(ci,pi).reshape(-1) for ci,pi in zip(c,p)])))
    z=np.column_stack((np.sin(origin*.4+index),np.cos(origin*.3-index),np.sin(origin*.8+index*.5)))
    private=G.private_design(index,z,active);xa=np.column_stack((private,np.ones(len(index)),c[origin]));xl=np.column_stack((xa,q[origin]));xs=np.column_stack((xl,u[origin]))
    gram=sum(a[s]*np.outer(np.r_[1,c[s]],np.r_[1,c[s]]) for s in dates)/sum(a)
    hp=O.penalty(len(active),B.roughness(knots),gram,True);pa=hp[:xa.shape[1],:xa.shape[1]];pl=hp[:-1,:-1]
    assert O.penalty(17,B.roughness(knots),gram,True).shape==(72,72)
    assert (xa.shape[1],xl.shape[1],xs.shape[1])==(14,29,30) and np.linalg.eigvalsh(hp).min()>=22/17-1e-12
    rho=np.exp(np.sin(origin)/40);ba=np.linspace(-.01,.01,xa.shape[1]);bl=np.r_[ba,np.zeros(15)];bs=np.r_[bl,0.]
    ja=O.original(xa,rho,w,pa,ba)['objective'];assert O.original(xl,rho,w,pl,bl)['objective']==ja and O.original(xs,rho,w,hp,bs)['objective']==ja
    beta=np.linspace(-.02,.02,xs.shape[1]);value=O.original(xs,rho,w,hp,beta)
    for j in range(len(beta)):
        step=np.zeros_like(beta);step[j]=1e-6
        fd=float((O.original(xs,rho,w,hp,beta+step)['objective']-O.original(xs,rho,w,hp,beta-step)['objective'])/Decimal('0.000002'))
        np.testing.assert_allclose(fd,float(value['gradient'][j]),rtol=2e-8,atol=2e-8)
    rank=G.rank(xa,q[origin],u[origin],w);assert rank['level_rank']==15 and rank['shape_rank']==1
    deficient=G.rank(np.column_stack((xa,xa[:,0])),q[origin],u[origin],w);assert deficient['level_rank']==15 and deficient['shape_rank']==1
    duplicate=G.rank(xa,q[origin],xa[:,0]+q[origin,1]+1e-15*np.sin(origin),w);assert duplicate['shape_rank']==0
    duplicate_level=q[origin].copy();duplicate_level[:,0]=xa[:,0];assert G.rank(xa,duplicate_level,u[origin],w)['level_rank']<15
    private,ready=G.private_query([0,1],np.array([[np.nan]*3,[np.nan]*3]),active,np.ones((3,3)));assert not ready[0] and ready[1] and private[1]==0
    # Rounded/deliberately distorted factor's stationary point is not an original certificate.
    b=.2;original_h=44.;surrogate_h=43.;response=math.exp(b)*(1+surrogate_h*b)
    wrong=O.original([[1.]],[response],[1.],[[surrogate_h]],[b]);right=O.original([[1.]],[response],[1.],[[original_h]],[b])
    assert float(wrong['gradient_inf'])<1e-11 and float(right['gradient_inf'])>.1
    return dict(passed=True,synthetic_only=True,optimizers=0,original_dense_gradients_checked=len(beta),nested_common_objectives=True,exact_ratio_context_invariant=True,analytic_quadrature_agree=True,full_augmented_rank=True,inactive_private_no_nan_multiply=True,transformed_only_certificate_rejected=True,historical_reads=0)
if __name__=='__main__':print(check())

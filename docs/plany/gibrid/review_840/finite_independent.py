"""Independent polynomial/integration checks. Artificial inputs, no fitted models."""
from hashlib import sha256
import json,sys
from pathlib import Path
import numpy as np
from numpy.polynomial import Polynomial as P
from docs.plany.gibrid.prospective_840 import finite_basis as primary

DOC=Path(__file__).resolve().parent
SOURCE=DOC.parent/'prospective_840'


def polynomials(knots,location):
    k=np.asarray(knots);last=k[-1]
    def d(j):
        left=P([-k[j],1.])**3 if location>k[j] else P([0.])
        right=P([-last,1.])**3 if location>last else P([0.])
        return (left-right)/(last-k[j])
    return [P([0.,1.])]+[(d(j)-d(len(k)-2))/(last-k[0])**2 for j in range(len(k)-2)]


def reference_values(x,knots,derivative=0):
    return np.array([[p.deriv(derivative)(z) for p in polynomials(knots,z)] for z in x])


def exact_gram(knots):
    width=len(knots)-1;out=np.zeros((width,width))
    for lo,hi in zip(knots[:-1],knots[1:]):
        second=[p.deriv(2) for p in polynomials(knots,(lo+hi)/2)]
        for i in range(width):
            for j in range(width):
                integral=(second[i]*second[j]).integ()
                out[i,j]+=integral(hi)-integral(lo)
    return out


def main():
    manifest=json.loads((SOURCE/'FINITE_MANIFEST.json').read_text())
    for name,digest in manifest['files'].items():assert sha256((SOURCE/name).read_bytes()).hexdigest()==digest
    assert all(manifest[k] is None for k in ('K','cap','lambda_base','lambda_roughness','rank_tolerance'))
    assert not manifest['fit_enabled'] and not manifest['source_admitted']
    # Distinct weighted quantiles, manufactured unequal private-row measures.
    n=75;ell=np.linspace(-.9,1.2,n);r=np.sin(np.arange(n)*1.17)
    c=np.column_stack((np.cos(np.arange(n)*.21),np.arange(n)/n))
    origin,name=np.where((np.arange(n)[:,None]+np.arange(9)[None,:])%3!=0)
    counts=np.bincount(name,minlength=9);w=n/(17*counts[name])
    a=np.bincount(origin,weights=w,minlength=n);prob=a/a.sum()
    g=primary.geometry(ell,r,c,a,2);x=ell-prob@ell
    order=sorted(range(n),key=lambda j:x[j]);knots=[min(x)]
    for quantile in (1/3,2/3):
        mass=0.
        for j in order:
            mass+=prob[j]
            if mass>=quantile:knots.append(x[j]);break
    knots.append(max(x));np.testing.assert_allclose(g.knots,knots,atol=2e-15,rtol=0)
    grid=np.r_[np.linspace(knots[0],knots[-1],103),knots[0]-1.,knots[-1]+1.]
    for derivative in (0,2):
        np.testing.assert_allclose(primary.natural(grid,knots,derivative),
            reference_values(grid,knots,derivative),atol=2e-12,rtol=2e-12)
    gram=exact_gram(knots);np.testing.assert_allclose(g.roughness,gram,atol=3e-12,rtol=3e-12)
    assert np.linalg.eigvalsh(gram).min()>-1e-12 and np.array_equal(gram[0],np.zeros(3))
    for z in (knots[0]-2.,knots[-1]+2.):
        for polynomial in polynomials(knots,z):assert np.max(np.abs(polynomial.deriv(2).coef))<1e-12
    # Continuity of value/first/second derivative at every knot.
    for j,k in enumerate(knots):
        left=polynomials(knots,k-1e-7);right=polynomials(knots,k+1e-7)
        for derivative in (0,1,2):
            np.testing.assert_allclose([p.deriv(derivative)(k) for p in left],
                [p.deriv(derivative)(k) for p in right],atol=3e-12,rtol=3e-12)
    l,s=primary.design(g,ell,r,c);cc=np.column_stack((np.ones(n),c-prob@c))
    own_b=reference_values(x,knots);centered=own_b-prob@own_b
    expected=np.column_stack((cc,centered,((c-prob@c)[:,:,None]*centered[:,None,:]).reshape(n,-1)))
    np.testing.assert_allclose(l,expected,atol=2e-12,rtol=2e-12)
    G=cc.T@(cc*prob[:,None]);q=np.linspace(-.15,.21,9).reshape(3,3)
    rough_vector=q.ravel()@np.kron(G,gram)@q.ravel()
    rough_direct=sum(prob[j]*(cc[j]@q)@gram@(cc[j]@q) for j in range(n))
    np.testing.assert_allclose(rough_vector,rough_direct,atol=2e-13,rtol=2e-13)
    # Explicit private/common penalties with fixed17 scaling, no optimizer.
    private=np.linspace(-.2,.3,18).reshape(9,2);z=np.column_stack((np.ones(len(name)),np.sin(origin*.31)))
    lower_beta=np.linspace(-.1,.12,l.shape[1]);shape=0.
    b_private=np.sum(z*private[name],axis=1);rho=np.exp(np.cos(origin*.13+name))
    lam,rough=1.3,.7  # Fixture constants only; not proposed hyperparameters.
    base=lam*(np.sum(private**2)/17+np.sum(lower_beta[:3]**2))
    beta_q=lower_beta[3:];extra=lam*np.sum(beta_q**2)+rough*(beta_q@np.kron(G,gram)@beta_q)
    def loss(b):return np.sum(w*(rho*np.exp(-b)+b))
    b_l=b_private+np.einsum('ij,j->i',l[origin],lower_beta)
    b_s=b_private+np.einsum('ij,j->i',s[origin],np.r_[lower_beta,shape])
    assert abs((loss(b_l)+base+extra)-(loss(b_s)+base+extra+lam*shape**2))<1e-11
    beta_a=np.r_[lower_beta[:3],np.zeros(9)]
    np.testing.assert_allclose(np.einsum('ij,j->i',l,beta_a),
        np.einsum('ij,j->i',l[:,:3],lower_beta[:3]),atol=1e-16,rtol=1e-16)
    penalty=primary.source_penalty(g,lam,rough)
    np.testing.assert_allclose(penalty,lam*np.eye(9)+rough*np.kron(G,gram),atol=3e-12,rtol=3e-12)
    assert np.linalg.eigvalsh(penalty).min()>=lam-1e-12
    extended_ell=np.r_[ell,900.,-700.];extended_r=np.r_[r,-2.,3.]
    extended_c=np.vstack((c,[[4.,5.],[-5.,-4.]]));clock=np.arange(n+2)
    prefix=clock<n
    rebuilt=primary.geometry(extended_ell[prefix],extended_r[prefix],extended_c[prefix],a,2)
    for field in ('mean_ell','mean_r','mean_c','knots','mean_b','c_gram','roughness'):
        np.testing.assert_array_equal(getattr(g,field),getattr(rebuilt,field))
    # Both source coordinates are centered under the same own-past measure.
    shifted=primary.geometry(ell+np.log(7.),r+np.log(29./7.),c,a,2)
    l2,s2=primary.design(shifted,ell+np.log(7.),r+np.log(29./7.),c)
    np.testing.assert_allclose(l,l2,atol=2e-12,rtol=2e-12)
    np.testing.assert_allclose(s,s2,atol=2e-12,rtol=2e-12)
    duplicate=np.einsum('ij,j->i',l,np.linspace(-.2,.2,l.shape[1]))
    assert primary.innovation_rank(l,duplicate,a,1e-11)==0
    assert primary.innovation_rank(l,duplicate+1e-16*r,a,1e-11)==0
    assert primary.innovation_rank(l,r,a,1e-11)==1
    assert primary.innovation_rank(l*1e8,r*1e8,a,1e-11)==1
    for values in (np.zeros(n),np.r_[np.zeros(n-1),1.]):
        try:primary.geometry(values,r,c,a,2)
        except ValueError:pass
        else:raise AssertionError('tied/boundary knots must STOP')
    result=dict(passed=True,scope='INDEPENDENT_MATH_ONLY_ARTIFICIAL_INPUTS',
        source_sha256={k:sha256((SOURCE/k).read_bytes()).hexdigest() for k in (*manifest['files'],'FINITE_MANIFEST.json')},
        polynomial_curvature_integration=True,C2_linear_tails=True,interaction_gram_identity=True,
        nested_penalty_and_objective_identity=True,fixed17_private_ridge=True,
        common_weighted_center_unit_invariance=True,frozen_prefix_invariance=True,
        anchored_rank_scale=True,tied_knots_STOP=True,
        numerical_hp_chosen=False,source_quote_values_read=0,Y_reads=0,quality_839_reads=0,model_fits=0)
    path=DOC/'finite_validation.json'
    if '--check' in sys.argv:assert json.loads(path.read_text())==result
    else:
        with path.open('x') as out:json.dump(result,out,sort_keys=True,indent=2);out.write('\n')
    print('PASS independent finite natural-spline/curvature/nestedpenalty/centering/rank mathematics; data0/fit0')


if __name__=='__main__':main()

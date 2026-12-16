"""Independent R1 weighted criterion checks; artificial arrays only."""
from pathlib import Path
import json
import numpy as np
from ordinary import objective,solve,design
rng=np.random.default_rng(10838)
# Unequal, partly disjoint calendars: D is union cardinality, not max(n_i).
ids=np.arange(9);counts=np.r_[np.arange(24,33),[0,6,21,0,6,21,0,6]]
idx=np.repeat(np.arange(17),counts);origin=np.concatenate([np.arange(n)+3*j for j,n in enumerate(counts)])
z=rng.uniform(-1,1,(len(idx),3));c=rng.uniform(0,1,(len(idx),3));q=rng.uniform(-1,1,(len(idx),2));rho=np.exp(rng.normal(0,.3,len(idx)))
worstgrad=0.;worsthess=0.
for head in ('N','A','V'):
    selected,x,w,pen,D=design(z,c,q,idx,origin,ids,head)
    assert D==len(np.unique(origin[np.isin(idx,ids)])) and D>max(counts[ids])
    np.testing.assert_allclose(w.sum(),D*len(ids)/17,atol=1.e-13)
    b=rng.normal(0,.02,x.shape[1]);value,g,H=objective(x,rho[selected],w,pen,b);eye=np.eye(len(b));eps=1.e-5
    gd=np.array([(objective(x,rho[selected],w,pen,b+eps*e)[0]-objective(x,rho[selected],w,pen,b-eps*e)[0])/(2*eps) for e in eye])
    hd=np.array([(objective(x,rho[selected],w,pen,b+eps*e)[1]-objective(x,rho[selected],w,pen,b-eps*e)[1])/(2*eps) for e in eye]).T
    worstgrad=max(worstgrad,float(abs(g-gd).max()));worsthess=max(worsthess,float(abs(H-hd).max()))
    assert abs(g-gd).max()<1.e-8 and abs(H-hd).max()<1.e-8
    beta,certificate=solve(x,rho[selected],w,pen);assert certificate['gradient_inf']<=1.e-11
    yy,neutral=solve(x,np.ones(len(x)),w,pen);np.testing.assert_allclose(yy,0,atol=1.e-14)
    permutation=rng.permutation(len(x));other,_=solve(x[permutation],rho[selected][permutation],w[permutation],pen)
    np.testing.assert_allclose(beta,other,atol=1.e-12,rtol=1.e-12)
    assert set(idx[selected])==set(ids)
# Positive heavy-tail and tiny-response cases keep the same objective/certificate.
for response in (1.e-6,1.e6):
    beta,certificate=solve(x,np.full(len(x),response),w,pen)
    assert certificate['gradient_inf']<=1.e-11
report=dict(passed=True,synthetic_only=True,historical_values_read=False,solver='root/trust-exact',
    gradient_fd_error=worstgrad,hessian_fd_error=worsthess,unequal_calendar_union_D=True,heavy_tail_ratios=[1.e-6,1.e6])
(Path(__file__).parent/'synthetic_validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)

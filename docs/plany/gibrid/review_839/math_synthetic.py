"""Independent 839 algebra, asynchronous centers and rank-gate counterexample. No fit/history."""
from pathlib import Path
import json
import numpy as np
rng=np.random.default_rng(10839);m=9;r=m-1
# Construct a zero-sum basis independently by QR of pairwise contrasts.
contrast=np.zeros((m,r))
for j in range(r):contrast[j,j]=1;contrast[-1,j]=-1
H=np.linalg.qr(contrast,mode='reduced')[0]
np.testing.assert_allclose(np.einsum('mi,mj->ij',H,H,optimize=False),np.eye(r),atol=1.e-14)
np.testing.assert_allclose(H.sum(0),0,atol=1.e-14)
counts=np.arange(26,35);idx=np.repeat(np.arange(m),counts)
s=np.concatenate([np.arange(n)+3*j for j,n in enumerate(counts)])
z=rng.uniform(-1,1,(len(idx),3));c=np.column_stack([s/100,(1+np.sin(s/4))/2,(1+np.cos(s/7))/2])
q=np.column_stack([np.tanh(np.sin(s/8)),np.tanh(np.cos(s/11))])
D=len(np.unique(s));w=D/(17*counts[idx]);np.testing.assert_allclose(w.sum(),D*m/17,atol=1.e-13);mu=np.array([q[idx==j].mean(0) for j in range(m)]);nu=np.array([c[idx==j].mean(0) for j in range(m)])
a=3*m;k=a+r;d=k+3*r;shared=d+2*r

def build(qq):
    mm=np.array([qq[idx==j].mean(0) for j in range(m)]);X=np.zeros((len(idx),9*m))
    for t,j in enumerate(idx):
        X[t,3*j:3*j+3]=z[t];X[t,a:k]=H[j]
        X[t,k:d]=np.outer(H[j],c[t]-nu[j]).ravel();X[t,d:shared]=np.outer(H[j],(qq[t]-mm[j])/2).ravel()
    X[:,shared:]=np.column_stack([np.ones(len(idx)),c,qq])
    return X
X=build(q);C=X[:,np.r_[np.arange(3*m),np.arange(shared,shared+6)]];I=X[:,np.r_[np.arange(d),np.arange(shared,shared+6)]]
assert C.shape[1]==3*m+6 and I.shape[1]==7*m+2 and X.shape[1]==9*m
for j in range(m):np.testing.assert_allclose(X[idx==j,k:shared].mean(0),0,atol=1.e-14)
# C is literally the R1 design: individual KGE and unchanged shared basis.
expected=np.zeros_like(C)
for t,j in enumerate(idx):expected[t,3*j:3*j+3]=z[t]
expected[:,-6:]=np.column_stack([np.ones(len(idx)),c,q]);np.testing.assert_array_equal(C,expected)
# Matched private nuisance columns are byte-identical in I and S.
np.testing.assert_array_equal(I[:,:d],X[:,:d])
eta=rng.normal(size=r);Xi=rng.normal(size=(r,3));Theta=rng.normal(size=(r,2))
intercept=np.einsum('ij,j->i',H,eta,optimize=False);Kappa=np.einsum('ij,jk->ik',H,Xi,optimize=False);Delta=np.einsum('ij,jk->ik',H,Theta,optimize=False)
np.testing.assert_allclose(Delta.sum(0),0,atol=1.e-14)
np.testing.assert_allclose(np.sum(Delta**2),np.sum(Theta**2),atol=1.e-14)
np.testing.assert_allclose(np.sum(Kappa**2),np.sum(Xi**2),atol=1.e-13)
np.testing.assert_allclose(np.sum(intercept**2),np.sum(eta**2),atol=1.e-14)
gamma=rng.normal(size=2);raw_slope=gamma+Delta/2
np.testing.assert_allclose(raw_slope.mean(0),gamma,atol=1.e-14)
np.testing.assert_allclose(11*np.sum(gamma**2)+11/17*np.sum(Delta**2),11*np.sum(raw_slope.mean(0)**2)+44/17*np.sum((raw_slope-raw_slope.mean(0))**2),atol=1.e-12)
query=np.array([.3,-.2]);q0=np.array([-.1,.4]);bS=np.sum(Delta*(query-mu),axis=1)/2;bK=np.sum(Delta*(q0-mu),axis=1)/2
np.testing.assert_allclose(bS-bK,np.einsum('ij,j->i',Delta,query-q0,optimize=False)/2,atol=1.e-14)
np.testing.assert_allclose((bS-bK).sum(),0,atol=1.e-14)
assert abs(bS.sum())>1.e-6 # Unequal centers do not imply zero-sum absolute private term.
assert abs((bS-bK)[1:].sum())>1.e-6
base=np.array([1.2]+[0.]*(m-1));clipped=np.clip(base+bS,-.5,.5)-np.clip(base+bK,-.5,.5)
assert abs(clipped.sum())>1.e-6
# Exact source/calendar confounding: naive residual-relative rank accepts numerical noise.
conf=build(2*c[:,:2]-1);nuisance=conf[:,np.r_[np.arange(d),np.arange(shared,shared+6)]]*np.sqrt(w)[:,None]
source=conf[:,d:shared]*np.sqrt(w)[:,None]
residual=source-np.einsum('ij,jk->ik',nuisance,np.linalg.lstsq(nuisance,source,rcond=1.e-12)[0],optimize=False)
sv=np.linalg.svd(residual,compute_uv=False);scale=np.linalg.svd(np.column_stack([nuisance,source]),compute_uv=False)[0]
naive=int((sv>1.e-12*sv[0]).sum());anchored=int((sv>1.e-12*scale).sum())
assert naive>0 and anchored==0
result=dict(passed=True,scope='PURE_MATH_ONLY',history_or_fit=False,asynchronous_centers=True,C_equals_R1_design=True,
    matched_nuisance=True,naive_noise_rank=naive,anchored_confounded_rank=anchored,residual_sigma_max=float(sv[0]),reference_sigma_max=float(scale))
(Path(__file__).parent/'math_validation.json').write_text(json.dumps(result,indent=2)+'\n');print(result)

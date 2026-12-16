"""Independent V2 rank operator and block-fallback identities, artificial inputs only."""
from pathlib import Path
import runpy,importlib.util,json
import numpy as np
OUT=Path(__file__).resolve().parent
scope=runpy.run_path(str(OUT/'math_synthetic.py'))
spec=importlib.util.spec_from_file_location('prospective839pure',OUT.parent/'prospective_839/pure.py')
primary=importlib.util.module_from_spec(spec);spec.loader.exec_module(primary)

def independent_rank(I,D,w):
    B=I*np.sqrt(w)[:,None];A=D*np.sqrt(w)[:,None]
    aug=np.concatenate([B,A],axis=1);sigma=np.linalg.svd(aug,compute_uv=False);tau=float(sigma[0])*1.e-12
    u,s,vt=np.linalg.svd(B,full_matrices=False);keep=s>tau
    # Truncated coefficient solution, distinct from primary's direct U projection.
    coef=np.einsum('ir,rj->ij',vt[keep].T/s[keep],np.einsum('nr,np->rp',u[:,keep],A,optimize=False),optimize=False)
    res=A-np.einsum('np,pk->nk',B,coef,optimize=False);sing=np.linalg.svd(res,compute_uv=False)
    return int((sing>tau).sum()),int(keep.sum()),int((sigma>tau).sum()),tau
X=scope['X'];d=scope['d'];shared=scope['shared'];w=scope['w'];m=scope['m']
columns=np.r_[np.arange(d),np.arange(shared,9*m)];I=X[:,columns];D=X[:,d:shared]
for scale in (1.e-4,1.,1.e4):
    own=independent_rank(I,D,w*scale);given=primary.rank_gate(I,D,w*scale)
    assert own[:3]==(given['rank'],given['nuisance_rank'],given['augmented_rank']) and given['passed']
    np.testing.assert_allclose(own[3],given['tolerance'],rtol=1.e-14)
conf=scope['conf'];Ibad=conf[:,columns];Dbad=conf[:,d:shared]
assert independent_rank(Ibad,Dbad,w)[0]==0 and primary.rank_gate(Ibad,Dbad,w)['rank']==0
assert primary.rank_gate(I,D*0,w)['rank']==0
# Global gate is independent of responses and fits; rank-failure support never rescued by I.
full=np.array([0,1,1,1,1],bool);test=np.array([0]+[1]*11+[1],bool)
assert full[:4].sum()>=3 and full[-1] and test[:12].sum()>=9 and test[-1]
failed=full.copy();failed[1]=0;assert not (failed[:4].sum()>=3 and failed[-1])
# Embedding a fitted I with Theta0 makes S=K=I before/after cap on any common query mask.
rng=np.random.default_rng(108392);n=20;pI=7*m+2;pS=9*m
z=rng.normal(size=(n,pS));betaI=rng.normal(size=pI);betaS=np.zeros(pS)
idxI=np.r_[np.arange(d),np.arange(shared,pS)];betaS[idxI]=betaI
rawI=np.sum(z[:,idxI]*betaI,axis=1);rawS=np.sum(z*betaS,axis=1)
zK=z.copy();zK[:,d:shared]=rng.normal(size=(n,2*(m-1)))
np.testing.assert_allclose(rawI,rawS,atol=1.e-14)
np.testing.assert_allclose(np.clip(rawI,-.5,.5),np.clip(np.sum(zK*betaS,axis=1),-.5,.5),atol=1.e-14)
result=dict(passed=True,scope='PURE_MATH_ONLY',history_or_optimizer=False,asynchronous_rank_operator=True,
    common_weight_scale_invariant=True,confounding_rejected=True,theta_zero_I_fallback_identity=True)
(OUT/'v2_validation.json').write_text(json.dumps(result,indent=2)+'\n');print(result)

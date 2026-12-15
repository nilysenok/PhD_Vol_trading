"""Portable projection witnesses. Operates only on caller-provided vectors."""
from fractions import Fraction as F
from numeric import (mp,real,evaluate,interval,iv,exact,enclosure,digest,rn_proof,
                     upper_pass,NumericalStop,PRECISIONS)
from projection import certify,matrix
from rank import build,project
POLICIES=('D','C','DC','U','UP','UV','UC','S','SM','SF','SG')

def balance(A,u):
    result=[]
    for col in zip(*A):
        terms=[a*b for a,b in zip(col,u)]
        raw=sum(terms,mp.iv.mpf(0))
        den=sum((abs(x) for x in terms),mp.iv.mpf(0))
        from real import ivmax
        ratio=interval(abs(raw)/ivmax(mp.iv.mpf(1),den))
        if not upper_pass(ratio):raise NumericalStop('direct balance exceeds 1e-12')
        result.append({'balance':interval(raw),'ratio':ratio})
    return result

def witness(B,X,mu,names,precision=96):
    proof,internal=build(B,X,mu,names,precision)
    active=proof['active_indices']
    identity=[[names[i],B[i].hex(),X[i].hex(),mu[i].hex()] for i in active]
    proof['portable_A_sha']=digest(identity)
    return proof,internal

def export(B,X,mu,z,policy,names,day_key):
    assert policy in POLICIES and len(z)==17
    raw=list(z);effective=raw[-1:]+raw[:-1] if policy in ('DC','UC') else raw
    original=certify(B,X,mu,effective)
    for p in PRECISIONS:
        try:
            mp.iv.dps=p
            proof,internal=witness(B,X,mu,names,p)
            active=proof['active_indices']
            assert proof['rank']==original['rank'],'old/new rank disagreement'
            cache={};zi=[evaluate(real(v),cache) for v in effective]
            projected=project(zi,active,internal)
            if proof['rank']==len(active) or len({real(effective[i]) for i in active})<=1:
                projected=[mp.iv.mpf(0) for _ in active]
            delta=[mp.iv.mpf(0) for _ in range(17)]
            for i,v in zip(active,projected):delta[i]=v/(2*mp.iv.sqrt(17))
            pi=[mp.iv.mpf('.5')+v for v in delta]
            pn=[mp.iv.mpf('.5')-v for v in delta]
            saved=original['pi'];negative=original['pi_N']
            rns=[rn_proof(interval(v),s) for v,s in zip(pi,saved)]
            nrns=[rn_proof(interval(v),s) for v,s in zip(pn,negative)]
            # This independent projection must enclose the same ideal correction.
            for a,b in zip(delta,original['_delta']):
                assert not (a.b<b.a or b.b<a.a),'disjoint ideal projection'
            A=[[evaluate(v,cache) for v in row] for row in matrix(B,X,mu)]
            ds=[iv(F.from_float(v)-F(1,2)) for v in saved]
            dn=[iv(F.from_float(v)-F(1,2)) for v in negative]
            rounding=[a-b for a,b in zip(ds,delta)]
            rnround=[a+b for a,b in zip(dn,delta)]
            certificate={'policy':policy,'precision':p,'active_indices':active,'rank':proof['rank'],
              'proof_ref':{'day_key':day_key,'sha256':digest(proof)},
              'z_raw':[enclosure(v,p,cache) for v in raw],
              'z_effective':[enclosure(v,p,cache) for v in effective],
              'delta_ideal':list(map(interval,delta)),'pi_ideal':list(map(interval,pi)),
              'pi_saved':[v.hex() for v in saved],'complement_saved':[v.hex() for v in negative],
              'rounding_delta':list(map(interval,rounding)),
              'complement_rounding_delta':list(map(interval,rnround)),
              'sum_complements_minus_one':[exact(F.from_float(a)+F.from_float(b)-1) for a,b in zip(saved,negative)],
              'RN64_proofs':rns,'complement_RN64_proofs':nrns,
              'ideal':balance(A,delta),'saved':balance(A,ds),'complement':balance(A,dn),
              'rounding_coarse_price':interval(sum((row[4]*d for row,d in zip(A,rounding)),mp.iv.mpf(0))),
              'right_rotation':1 if policy in ('DC','UC') else 0,
              'legacy_precision':original['digits']}
            return certificate,proof,delta,original
        except NumericalStop:pass
    raise NumericalStop('portable certificate unresolved at 768')

def geometry(d,u,ready=True):
    if not ready:
        return dict(ready=False,reason='public_not_ready',norm_D_squared=None,norm_U_squared=None,
                    dot=None,cosine=None,zero_D=None,zero_U=None,sign_flips=None,
                    unresolved_signs=None,sign_D=None,sign_U=None)
    def sign(v):
        if v.a>0:return 1
        if v.b<0:return -1
        if v.a==v.b==0:return 0
        raise NumericalStop('unresolved geometric sign')
    sd,su=list(map(sign,d)),list(map(sign,u))
    nd=sum((x**2 for x in d),mp.iv.mpf(0));nu=sum((x**2 for x in u),mp.iv.mpf(0))
    product=sum((a*b for a,b in zip(d,u)),mp.iv.mpf(0))
    cosine=None if nd.a==nd.b==0 or nu.a==nu.b==0 else interval(product/mp.iv.sqrt(nd*nu))
    return dict(ready=True,reason='zero_norm' if cosine is None else None,
                norm_D_squared=interval(nd),norm_U_squared=interval(nu),dot=interval(product),
                cosine=cosine,sign_D=sd,sign_U=su,zero_D=sd.count(0),zero_U=su.count(0),
                sign_flips=sum(a*b<0 for a,b in zip(sd,su)),unresolved_signs=0)

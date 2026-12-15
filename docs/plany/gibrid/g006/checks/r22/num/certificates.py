"""Portable ideal/saved balances and linked day rank proof."""
from fractions import Fraction as F
from mpmath import iv
from portable import I,frac,pack,bounds,normalized,round_certificate,Stop,text


def project(q, original, proof, raw, effective, exact=None):
    n=17; active=proof['active_indices']
    if len(raw)!=n or len(effective)!=n:
        raise Stop('signal vector length')
    if any(bounds(v)[0]<0 or bounds(v)[1]>1 for v in raw+effective):
        raise Stop('signal range')
    delta=[I(0)]*n
    zero_proof=dict(kind='empty_active') if not active else None
    if exact is not None:
        exact=list(map(frac,exact))
        if any(not bounds(v)[0]<=e<=bounds(v)[1] for v,e in zip(effective,exact)):
            raise Stop('exact signal witness outside interval')
        basis=[[F(v) for v in row] for row in proof['basis']]
        norms=[F(v) for v in proof['norms']]
        remainder=[exact[i] for i in active]
        for vector,norm in zip(basis,norms):
            coefficient=sum(a*b for a,b in zip(remainder,vector))/norm
            remainder=[a-coefficient*b for a,b in zip(remainder,vector)]
        if all(v==0 for v in remainder):
            zero_proof=dict(kind='exact_rational_span',z=list(map(text,exact)))
    if zero_proof is None:
        for k,i in enumerate(active):
            delta[i]=sum((a*effective[j] for a,j in zip(q[k],active)),I(0))/(2*iv.sqrt(17))
    pi=[I(F(1,2))+v for v in delta]
    saved=[round_certificate(v) for v in pi]
    complement=[round_certificate(1-v) for v in pi]
    ps=[frac(float.fromhex(v['saved'])) for v in saved]
    ns=[frac(float.fromhex(v['saved'])) for v in complement]
    rounding=[I(p)-v for p,v in zip(ps,pi)]
    cr=[I(p)-(1-v) for p,v in zip(ns,pi)]
    balance={}
    for label,vector in [('ideal',delta),('saved',[I(v-F(1,2)) for v in ps]),
                         ('complement',[I(v-F(1,2)) for v in ns])]:
        balance[label]=[normalized([row[j]*vector[i] for row,i in zip(original,active)]) for j in range(5)]
    price=sum((row[4]*rounding[i] for row,i in zip(original,active)),I(0))
    payload=dict(precision=iv.dps,active_indices=active,rank=proof['rank'],
        z_raw=list(map(pack,raw)),z_effective=list(map(pack,effective)),
        delta_ideal=list(map(pack,delta)),pi_ideal=list(map(pack,pi)),
        pi_saved=[v['saved'] for v in saved],complement_saved=[v['saved'] for v in complement],
        rounding_proofs=saved,complement_rounding_proofs=complement,
        rounding_delta=list(map(pack,rounding)),complement_rounding_delta=list(map(pack,cr)),
        complement_saved_residual=[text(p+m-1) for p,m in zip(ps,ns)],
        guarantees=balance,rounding_coarse_price=pack(price),zero_witness=zero_proof)
    return payload,delta


def sign(value, zero_proof=None):
    lo,hi=bounds(value)
    if lo>0:
        return 1,dict(kind='positive_interval',interval=pack(value))
    if hi<0:
        return -1,dict(kind='negative_interval',interval=pack(value))
    if lo==hi==0 and zero_proof is not None:
        return 0,zero_proof
    raise Stop('unresolved geometric sign')


def geometry(d,u,zero_d=None,zero_u=None):
    nd=sum((v*v for v in d),I(0));nu=sum((v*v for v in u),I(0))
    dot=sum((a*b for a,b in zip(d,u)),I(0))
    sd=[sign(v,zero_d[i] if isinstance(zero_d,list) else zero_d) for i,v in enumerate(d)]
    su=[sign(v,zero_u[i] if isinstance(zero_u,list) else zero_u) for i,v in enumerate(u)]
    null=bounds(nd)==(0,0) or bounds(nu)==(0,0)
    cosine=None if null else pack(dot/iv.sqrt(nd*nu))
    return dict(ready=True,reason='zero_norm' if null else None,
        norm_D_squared=pack(nd),norm_U_squared=pack(nu),dot=pack(dot),cosine=cosine,
        signs_D=[v[0] for v in sd],signs_U=[v[0] for v in su],
        sign_proofs_D=[v[1] for v in sd],sign_proofs_U=[v[1] for v in su],
        zero_D=sum(v[0]==0 for v in sd),zero_U=sum(v[0]==0 for v in su),
        sign_flips=sum(a[0]*b[0]<0 for a,b in zip(sd,su)),unresolved_signs=0)


def cold_geometry():
    return dict(ready=False,reason='public_not_ready',norm_D_squared=None,
        norm_U_squared=None,dot=None,cosine=None,signs_D=None,signs_U=None,
        sign_proofs_D=None,sign_proofs_U=None,zero_D=None,zero_U=None,
        sign_flips=None,unresolved_signs=None)

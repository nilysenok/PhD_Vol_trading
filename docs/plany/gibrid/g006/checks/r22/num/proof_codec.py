"""Lossless recipe for redundant proof arrays; no historical state."""
from portable import digest,Stop
import rank

OMITTED=('basis','norms','reduced_log_coefficients')


def encode(proof):
    # All log residual coefficients/bases, pivots, GCD splits remain explicit.
    out={k:v for k,v in proof.items() if k not in OMITTED}
    return dict(codec='rank_v1_derived_arrays',retained=out,
                full_proof_sha256=digest(proof))


def decode(encoded,b,x,mu):
    if encoded['codec']!='rank_v1_derived_arrays':
        raise Stop('unknown proof codec')
    from mpmath import iv
    iv.dps=encoded['retained']['precision']
    full=rank.build(b,x,mu)[2]
    retained={k:v for k,v in full.items() if k not in OMITTED}
    if retained!=encoded['retained'] or digest(full)!=encoded['full_proof_sha256']:
        raise Stop('derived rank proof corrupted')
    return full

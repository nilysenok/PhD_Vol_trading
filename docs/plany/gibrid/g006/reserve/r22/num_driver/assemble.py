"""NUM day assembly for authenticated driver; frozen NUM functions unchanged."""
from bootstrap import canonical,digest
from numeric import real,enclosure,certified_enclosures,validate_dates
from certificates import export,geometry,POLICIES
from archive import MENU
from s_digest import expressions,certificate

def assemble(branch,block,cut,s,names,B,X,mu,ideals,scores,ready,source_cut,proof_registry):
    timing=validate_dates(s,cut,source_cut,'author')
    assert validate_dates(s,cut,cut,'independent')['source_cut']==timing['source_cut']
    d=dict(branch=branch,block=block,cut=cut,s=s,**timing)
    enc,rn,p=certified_enclosures(ideals,mu)
    d.update(B=[v.hex() for v in B],X=[v.hex() for v in X],mu_saved=[v.hex() for v in mu],
             mu_ideal=enc,mu_RN64_proofs=rn,mu_precision=p,
             ready_D=ready['D'],ready_U=ready['U'],ready_S=ready['S'])
    pi={k:[(0. if k=='B' else 1. if k=='X' else .5).hex()]*17 for k in MENU}
    statuses={k:{'status':'deterministic' if k in ('B','X','Q0') else 'cold'} for k in MENU}
    for other,origin in (('DN','D'),('UN','U'),('SN','S')):
        statuses[other].update(source_policy=origin,operation='ideal_complement')
    proofs={};certs=[];deltas={};reproduced={}
    for policy in POLICIES:
        group='S' if policy in ('S','SM','SF','SG') else 'U' if policy in ('U','UP','UV','UC') else 'D'
        if not ready[group]:continue
        c,proof,delta,legacy=export(B,X,mu,scores[policy],policy,names,[branch,block,s])
        c.update(branch=branch,block=block,cut=cut,s=s)
        fingerprint=digest(proof)
        if fingerprint not in proof_registry:
            proof_registry[fingerprint]=[branch,block,s];proofs[fingerprint]=proof
        c['proof_ref']['day_key']=proof_registry[fingerprint]
        # Dictionary is scoped to one branch and one block/prefix by the writer.
        assert c['proof_ref']['day_key'][:2]==[branch,block]
        certs.append(c);deltas[policy]=delta;pi[policy]=c['pi_saved'];statuses[policy]={'status':'ready'}
        if policy in ('D','U','S'):
            other={'D':'DN','U':'UN','S':'SN'}[policy]
            pi[other]=c['complement_saved'];statuses[other]={'status':'ready','source_policy':policy,'operation':'ideal_complement'}
        effective=scores[policy][-1:]+scores[policy][:-1] if policy in ('DC','UC') else scores[policy]
        reproduced[(policy,'score')]=expressions(effective)
        reproduced[(policy,'certificate')]=certificate(legacy)
    d.update(pi_saved=pi,policy_status=statuses,proofs=proofs,old_ideal_status='NOT_SIGNED_AS_SEPARATE_OLD_INTERVAL')
    g=geometry(deltas.get('D'),deltas.get('U'),ready['D'] and ready['U'])
    g.update(branch=branch,block=block,cut=cut,s=s)
    return d,certs,g,reproduced

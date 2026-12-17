"""Independent fake committed-tree recovery permissions, without HTTP."""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import json
from ..source_alfred_bulk_civil_recovery import gates as G
from ..source_alfred_bulk_civil_review.pure import denied


def run():
    remaining=G.remaining()
    root=G.ROOT;binding=json.loads((root/'old_bindings.json').read_text())
    paths=[root/n for n in G.PRIMARY]+[root/'old_bindings.json']
    files={p:p.read_bytes() for p in paths}
    review=root.parent/'source_alfred_bulk_civil_recovery_review/validation.json'
    verdict=dict(passed=True,network_calls=0,
        primary_sha256={n:sha256(files[root/n]).hexdigest() for n in G.PRIMARY},
        old_bindings_sha256=sha256(files[root/'old_bindings.json']).hexdigest())
    files[review]=json.dumps(verdict).encode();original=dict(original_frozen=True)
    provenance=dict(code_sha256=verdict['primary_sha256'],old_bindings_sha256=verdict['old_bindings_sha256'],
        independent_review_sha256=sha256(files[review]).hexdigest(),original=original)
    permission=dict(root_authorized=True,scope='CIVIL3334_RECOVERY_V2_METADATA_ONLY',
        cli_flag='--recover-civil-v2-root-authorized',provenance=provenance,
        request_cap_new=44,body_byte_cap_new=12096108,inherited_requests=10,inherited_bytes=648308,
        reused=list(G.REUSED),retry=G.RETRY,first_requests=[r['batch_id'] for r in remaining if r['batch_id']!=G.RETRY],
        source_model_admission=False,predictor_admission=False)
    grant=root/'ROOT_RECOVERY_GRANT.json';files[grant]=json.dumps(permission).encode()
    def call(changed=None,override=None,old=None):
        live=dict(files)
        if changed:live[changed]+=b' '
        if override:live.update(override)
        def read(p):return live[p]
        # frozen() resolves the original repository, independently of fake work.
        from ..source_alfred_bulk_civil.gates import REPO
        def git(args,**kwargs):
            return (live if override else files)[REPO/args[-1].split(':',1)[1]]
        with patch.object(Path,'read_bytes',read),patch.object(Path,'read_text',lambda p,*a,**k:read(p).decode()),\
            patch('subprocess.check_output',git),patch.object(G,'original_guard',return_value=original),\
            patch.object(G,'snapshot',return_value=binding if old is None else old),\
            patch.object(G,'remaining',return_value=remaining):return G.guard()
    assert call()[0]==binding
    for p in files:denied(lambda p=p:call(changed=p))
    denied(lambda:call(old={**binding,'NEW_ORPHAN.tmp':'0'*64}))
    mutations=[('root_authorized',False),('scope','WRONG'),('cli_flag','WRONG'),('provenance',{}),
        ('request_cap_new',45),('body_byte_cap_new',12096109),('inherited_requests',9),('inherited_bytes',0),
        ('reused',[]),('retry','VXVCLS_C04'),('first_requests',[]),('source_model_admission',True),('predictor_admission',True)]
    for key,value in mutations:
        bad={**permission,key:value};denied(lambda bad=bad:call(override={grant:json.dumps(bad).encode()}))
    return dict(passed=True,committed_path_mutations=len(files),grant_semantic_mutations=len(mutations),
        new_old_orphan_STOP=True,positive_case_metadata_only=True,HTTP_requests=0)


if __name__=='__main__':print(run())

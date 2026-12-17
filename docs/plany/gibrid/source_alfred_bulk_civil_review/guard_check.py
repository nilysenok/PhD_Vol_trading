"""Independent fake committed-tree bindings; no real collection/network."""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import json
from ..source_alfred_bulk_civil import gates as G
from .pure import denied


def run():
    paths=([G.ROOT/n for n in G.PRIMARY]+[G.PLAN/n for n in G.PLAN_FILES]+
        [G.REPO/n for n in G.DEPENDENCIES])
    files={p:p.read_bytes() for p in paths}
    review=G.ROOT.parent/'source_alfred_bulk_civil_review/validation.json'
    registry=G.ROOT/'finite_registry.json'
    check=dict(passed=True,network_calls=0,
        primary_sha256={n:sha256(files[G.ROOT/n]).hexdigest() for n in G.PRIMARY},
        dependency_sha256={n:sha256(files[G.REPO/n]).hexdigest() for n in G.DEPENDENCIES},
        plan_sha256={n:sha256(files[G.PLAN/n]).hexdigest() for n in G.PLAN_FILES})
    files[review]=json.dumps(check).encode()
    bindings={}
    for series in G.SERIES:
        prefix=G.ROOT/('FAKE_'+series)
        verdict=dict(passed=True,series=series,certificate='FINITE_STATE_EQUIVALENCE_LAST_KNOWN_FINITE_21D',
            vintages=['2014-06-07','2018-01-03'],bulk_window=['2014-05-17','2018-01-03'],network_requests=0,
            reference_windows=[dict(vintage=d) for d in ('2014-06-07','2018-01-03')])
        for k in ('exact_finite_date_sets','exact_decimal_values','full_reference_windows','future_cells_missing_tokens','selected_state_api_equal'):verdict[k]=True
        for k in ('raw_statuses_equated','outside_reference_numeric_cells_parsed','fill_performed','source_model_admission','predictor_admission'):verdict[k]=False
        for k in ('zip_sha256','reference_bindings_sha256','code_digest'):verdict[k]='a'*64
        bindings[series]={}
        def add(kind,obj):
            p=prefix.with_name(prefix.name+'_'+kind+'.json');files[p]=json.dumps(obj).encode()
            bindings[series][kind]=dict(path=str(p.relative_to(G.REPO)),sha256=sha256(files[p]).hexdigest())
        if series=='VIXCLS':
            add('original_strict_result',dict(series=series,passed=False))
            verdict['original_strict_result_sha256']=bindings[series]['original_strict_result']['sha256']
        add('finite_certificate',verdict)
        add('metadata_verdict',dict(passed=True,numeric_values_parsed=False))
        add('independent_actual_validation',dict(passed=True,actual_source_only=True,
            exact_finite_maps_equal=True,selected_states_equal=True,full_reference_windows=True,
            primary_result_sha256=bindings[series]['finite_certificate']['sha256'],ZIP_sha256=verdict['zip_sha256'],
            source_model_admission=False,predictor_admission=False,network_requests=0,
            RussianY_or_forecast_reads=0,outside_reference_numeric_values_parsed=False))
        p=prefix.with_name(prefix.name+'_review.md');files[p]=b'Independent actual source-only review'
        bindings[series]['independent_actual_review']=dict(path=str(p.relative_to(G.REPO)),sha256=sha256(files[p]).hexdigest())
    files[registry]=json.dumps(bindings).encode()
    provenance=dict(code_sha256=check['primary_sha256'],finite_registry_sha256=sha256(files[registry]).hexdigest(),
        independent_review_sha256=sha256(files[review]).hexdigest(),civil_manifest_sha256=sha256(files[G.PLAN/'manifest.json']).hexdigest())
    grant=G.ROOT/'ROOT_COLLECTION_GRANT.json'
    permission=dict(root_authorized=True,scope='CIVIL3334_SOURCE_METADATA_ONLY',cli_flag='--collect-civil-root-authorized',
        provenance=provenance,request_cap=58,body_byte_cap=15794810,origins=1667,keys=3334,carriers=28,
        source_model_admission=False,predictor_admission=False)
    files[grant]=json.dumps(permission).encode()
    def run_guard(changed=None,committed_override=None):
        live=dict(files)
        if committed_override:live.update(committed_override)
        if changed:live[changed]=live[changed]+b' '
        def read(p):return live[p]
        def text(p,*a,**k):return read(p).decode()
        def git(args,**kwargs):
            relative=args[-1].split(':',1)[1];return (live if committed_override else files)[G.REPO/relative]
        with patch.object(Path,'read_bytes',read),patch.object(Path,'read_text',text),patch('subprocess.check_output',git):
            return G.guard()
    assert run_guard()['finite_registry_sha256']==sha256(files[registry]).hexdigest()
    for p in files:denied(lambda p=p:run_guard(p))
    mutations=[('root_authorized',False),('scope','WRONG'),('request_cap',59),('body_byte_cap',15794811),
        ('origins',1666),('keys',3333),('carriers',27),('source_model_admission',True),('predictor_admission',True),
        ('cli_flag','WRONG'),('provenance',{})]
    for key,value in mutations:
        bad={**permission,key:value}
        denied(lambda bad=bad:run_guard(committed_override={grant:json.dumps(bad).encode()}))
    # CLI must fail absent explicit flag before importing runtime or touching a work tree.
    from ..source_alfred_bulk_civil import cli
    with patch('sys.argv',['civil']),patch.object(G,'guard',side_effect=AssertionError('unexpected guard')):
        try:cli.main()
        except SystemExit:pass
        else:raise AssertionError('automatic network entry')
    return dict(passed=True,committed_path_mutations=len(files),grant_semantic_mutations=len(mutations),fake_positive_metadata_only=True,
        no_automatic_entry=True,HTTP_requests=0)

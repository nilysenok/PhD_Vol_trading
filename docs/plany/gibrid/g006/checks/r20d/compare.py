"""R20-D §23: frozen results only; no author code or document contents."""
import csv,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
AUTHOR=HERE.parents[1]/'reserve/r20d'
WHITELIST=('R20_D_SIX_FIELDS.csv','R20_D_IDENTIFIERS.csv','R20_D_REFERENCES.csv','R20_D_UNKNOWN.csv','R20_D_PROTOCOL.json','INITIAL_PROTOCOL.json')
def sha(b):return hashlib.sha256(b).hexdigest()
def load(p):return json.loads(p.read_bytes())
def rows(name):
    with (AUTHOR/name).open(newline='') as f:return list(csv.DictReader(f))
def main():
    ownfreeze=load(HERE/'FROZEN.json')
    for name,digest in ownfreeze.items():assert sha((HERE/name).read_bytes())==digest
    af=load(AUTHOR/'FREEZE.json');assert af['status']=='FROZEN_BEFORE_COMPARISON'
    for name in WHITELIST:assert sha((AUTHOR/name).read_bytes())==af['files'][name]
    assert (HERE/'PROJECTION.csv').read_bytes()==(AUTHOR/'R20_D_SIX_FIELDS.csv').read_bytes()
    oi=load(HERE/'R20_D_IDENTIFIERS.json');orr=load(HERE/'R20_D_REFERENCES.json')
    ai=rows('R20_D_IDENTIFIERS.csv');ar=rows('R20_D_REFERENCES.csv')
    assert len(oi)==len(ai)==1053 and len(orr)==len(ar)==122
    idmap={r['reference_id']:a['reference_id'] for r,a in zip(orr,ar)}
    checks=['commit','path','expected_sha256','actual_sha256_status','git_presence','section_status']
    for own,other in zip(orr,ar):
        for k in checks:assert own[k]==other[k],(own['reference_id'],k)
        assert own['section_whitelist']==json.loads(other['section_whitelist'])==[]
        assert other['actual_sha256']==''
        assert not own['conflicting_declared_version'] and other['conflict_status']=='none'
        assert own['reference_status']=='confirmed_metadata' and other['reference_status']=='metadata_only'
        assert other['git_mode'] in ('100644','100755')
    for own,other in zip(oi,ai):
        for k in ('ordinal','n'):assert own[k]==int(other[k])
        assert own['pravilo']==other['pravilo']
        assert idmap[own['card_reference_id']]==other['card_reference_id']
        if own['amendment_reference_id'] is None:
            assert other['amendment_reference_id']=='none'
            assert own['amendment_status']==other['amendment_status']=='no_recorded_amendment'
        else:assert idmap[own['amendment_reference_id']]==other['amendment_reference_id']
        assert other['provenance_status']=='metadata_only'
    assert rows('R20_D_UNKNOWN.csv')==[]
    op=load(HERE/'R20_D_PROTOCOL.json');ap=load(AUTHOR/'R20_D_PROTOCOL.json')
    for k in ('roster_sha256','whitelist','duplicate_pairs','document_blobs_read'):assert op[k]==ap[k]
    assert op['projection_sha256']==ap['six_field_projection_sha256']
    assert op['unique_pairs']==ap['identifiers']==1053
    assert ap['references']==122 and ap['unknown_references']==ap['conflicting_references']==0
    assert ap['actual_document_sha256_computed']==ap['forecast_openings']==ap['loss_openings']==0
    assert ap['relationship_search'] is False
    assert ap['actual_sha256_status']=='not_read' and ap['section_status']=='not_authorized' and ap['section_whitelist']==[]
    initial=load(AUTHOR/'INITIAL_PROTOCOL.json')
    assert initial['commit_R0']=='26a2d256dd7e929f58f648a3104cf7a091c0be82'
    assert initial['path']=='docs/plany/gibrid/g006/reserve/inventory.csv'
    assert initial['whitelist']==op['whitelist']
    result=dict(status='PASS_D_METADATA',own_freeze_verified=True,author_result_hashes_verified=list(WHITELIST),
        projection_bytes_equal=True,identifiers_checked=1053,references_checked=122,unknown_references=0,
        format_differences=['reference_id: own zero-based integers / author d0001…',
        'absent amendment: own null / author none',
        'success label: own confirmed_metadata / author metadata_only; both metadata only, actual SHA not_read',
        'author separately exports git_mode and provenance_status; own verifies ordinary-file predicate'],
        discrepancies=[],author_code_read=False,document_contents_read=False,new_forecasts=0,new_losses=0,
        author_freeze_sha256=sha((AUTHOR/'FREEZE.json').read_bytes()))
    with (HERE/'COMPARISON.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()

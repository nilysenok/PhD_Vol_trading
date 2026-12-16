"""Independent redaction audit; never prints HTTP cookie names or values."""
from pathlib import Path
from datetime import datetime,timedelta
import hashlib,json,sys

BASE=Path(__file__).resolve().parents[1]
SRC=BASE/'source_nfci_pit'
OUT=Path(__file__).resolve().parent


def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items() if k.lower()!='set-cookie'}
    if isinstance(x,list):return [clean(v) for v in x]
    return x


def no_cookie(x):
    if isinstance(x,dict):
        assert all(k.lower()!='set-cookie' for k in x)
        for v in x.values():no_cookie(v)
    elif isinstance(x,list):
        for v in x:no_cookie(v)
    elif isinstance(x,str):assert '_abck=' not in x.lower()


def semantic_sha(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()


def api_equivalence(original_path,public_path):
    from docs.plany.gibrid.source_nfci_pit.interface import MetadataArchive,SourceNotAdmitted,IncompleteCollection
    original=MetadataArchive(manifest_path=original_path)
    public=MetadataArchive(manifest_path=public_path)
    assert set(original.records)==set(public.records) and len(public.records)==153
    count=0
    for series,vintage in original.records:
        origin=datetime.strptime(vintage,'%Y-%m-%d').date()+timedelta(days=2)
        assert original.metadata_state(origin,series)==public.metadata_state(origin,series)
        count+=1
    frozen=json.loads((OUT/'partial_snapshot.json').read_text())
    for r in frozen['native_37_origins_h1_h5_h22']+frozen['initial_2014_states']:
        origin=datetime.strptime(r['origin'],'%Y-%m-%d').date()
        assert original.metadata_state(origin,r['series'])==public.metadata_state(origin,r['series'])
        count+=1
    for archive in (original,public):
        try:archive.metadata_state(datetime(2018,1,5).date(),'NFCI')
        except IncompleteCollection:pass
        else:raise AssertionError('late collection leaked into frozen source metadata')
        try:archive.model_states()
        except SourceNotAdmitted:pass
        else:raise AssertionError('model gate opened')
    return count


def linkage():
    path=SRC/'public/LINKAGE.json'
    metadata=json.loads(path.read_text());links=metadata['links']
    for link in links:
        raw=(SRC/link['original_path']).read_bytes()
        public=(SRC/link['public_path']).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==link['original_sha256']
        assert hashlib.sha256(public).hexdigest()==link['public_sha256']
        a,b=json.loads(raw),json.loads(public);no_cookie(b)
        assert clean(a)==b
    listed={Path(link['public_path']).name for link in links}
    actual={p.name for p in (SRC/'public').glob('*.json') if p.name!='LINKAGE.json'}
    derived=actual-listed
    assert listed<=actual and derived<={'ORIGINAL_JSON_AUDIT.json'}
    derived_hashes={}
    for name in derived:
        blob=(SRC/'public'/name).read_bytes();no_cookie(json.loads(blob))
        derived_hashes[name]=hashlib.sha256(blob).hexdigest()
    return dict(linkage_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                json_copies_verified=len(links),public_files=sorted(actual),derived_files=derived_hashes)


def audit(original_path,public_path):
    original_path=original_path.resolve();public_path=public_path.resolve()
    old=original_path.read_bytes();new=public_path.read_bytes()
    old_json=json.loads(old);new_json=json.loads(new)
    no_cookie(new_json)
    assert clean(old_json)==new_json,'Redaction changed non-cookie metadata'
    original_sha=hashlib.sha256(old).hexdigest()
    frozen=json.loads((OUT/'partial_snapshot.json').read_text())
    assert original_sha==frozen['manifest_sha256']
    assert len(old_json)==len(new_json)==153
    api_count=api_equivalence(original_path,public_path)
    checked_linkage=linkage()
    return dict(status='PASS_PUBLIC_REDACTED_153_METADATA_EQUIVALENCE',
                original_sha256=original_sha,public_sha256=hashlib.sha256(new).hexdigest(),
                redacted_semantic_sha256=semantic_sha(new_json),records=153,
                api_state_comparisons=api_count,model_gate_unchanged=True,
                historical_partial_snapshot_sha256=hashlib.sha256((OUT/'partial_snapshot.json').read_bytes()).hexdigest(),
                public_path=str(public_path.relative_to(BASE)),original_raw_retained_locally=True,
                source_model_admission=False,linkage=checked_linkage)


def check():
    result=json.loads((OUT/'publication_validation.json').read_text())
    public_path=BASE/result['public_path']
    sidecar=SRC/'public/LINKAGE.json'
    for name,expected in result['linkage']['derived_files'].items():
        b=(SRC/'public'/name).read_bytes();no_cookie(json.loads(b))
        assert hashlib.sha256(b).hexdigest()==expected
    assert hashlib.sha256(sidecar.read_bytes()).hexdigest()==result['linkage']['linkage_sha256']
    for link in json.loads(sidecar.read_text())['links']:
        copy=(SRC/link['public_path']).read_bytes()
        assert hashlib.sha256(copy).hexdigest()==link['public_sha256']
        no_cookie(json.loads(copy))
    b=public_path.read_bytes();rows=json.loads(b);no_cookie(rows)
    assert hashlib.sha256(b).hexdigest()==result['public_sha256']
    assert semantic_sha(rows)==result['redacted_semantic_sha256']
    frozen=json.loads((OUT/'partial_snapshot.json').read_text())
    assert hashlib.sha256((OUT/'partial_snapshot.json').read_bytes()).hexdigest()==result['historical_partial_snapshot_sha256']
    assert frozen['manifest_sha256']==result['original_sha256']
    keys={(r['series'],r['vintage_date']):r for r in rows}
    assert set(keys)=={(r['series'],r['friday']) for r in frozen['records']}
    for record in frozen['records']:
        public=keys[record['series'],record['friday']]
        assert public['sha256']==record['sha256']
        blob=(SRC/'weekly/bodies'/public['file']).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==record['sha256']
    from docs.plany.gibrid.source_nfci_pit.interface import MetadataArchive,IncompleteCollection,SourceNotAdmitted
    from docs.plany.gibrid.source_nfci_pit_review.partial_metadata import state
    archive=MetadataArchive(manifest_path=public_path)
    entries={(r['series'],r['friday']):r for r in frozen['records']}
    queries=[(datetime.strptime(v,'%Y-%m-%d').date()+timedelta(days=2),s) for s,v in keys]
    queries += [(datetime.strptime(r['origin'],'%Y-%m-%d').date(),r['series'])
                 for r in frozen['native_37_origins_h1_h5_h22']+frozen['initial_2014_states']]
    for origin,series in queries:
        got=archive.metadata_state(origin,series);expected=state(entries,origin,series)
        assert got.value==expected['value'] and got.known==expected['known']
        assert got.required_friday.isoformat()==expected['requiredFriday']
        assert got.earliest_origin.isoformat()==expected['earliestOrigin']
        assert got.observation_date.isoformat()==expected['observationDate']
        assert got.observation_age_days==expected['observationAgeDays']
        assert got.vintage_age_days==expected['vintageAgeDays'] and got.body_sha==expected['sha256']
    try:archive.metadata_state(datetime(2018,1,5).date(),'NFCI')
    except IncompleteCollection:pass
    else:raise AssertionError('late snapshot leaked')
    try:archive.model_states()
    except SourceNotAdmitted:pass
    else:raise AssertionError('model gate opened')
    print('PASS: public manifest hashes, frozen source lineage and 153 source keys; model gate closed')


def main():
    if '--check' in sys.argv:check();return
    assert len(sys.argv)==3,'Usage: publication_check.py ORIGINAL PUBLIC, or --check'
    result=audit(Path(sys.argv[1]),Path(sys.argv[2]))
    (OUT/'publication_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':main()

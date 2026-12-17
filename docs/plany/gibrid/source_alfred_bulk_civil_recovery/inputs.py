"""Bind old STOP and byte-exact accepted carriers without reading quote rows."""
from hashlib import sha256
import json,shutil
from .spec import OLD,ROOT,REUSED,RETRY,batches
from ..source_alfred_bulk_civil.schema import metadata,form


def digest(path):return sha256(path.read_bytes()).hexdigest()


def snapshot(old=OLD):
    result=json.loads((old/'RUN_RESULT.json').read_text())
    assert result['transport_metadata_complete'] is False
    assert (result['carriers'],result['derived_keys'],result['http_attempts'],result['observed_body_bytes'])==(7,896,10,648308)
    budget=json.loads((old/'budget.json').read_text());assert budget['stop'] and not budget['holds']
    failed=json.loads((old/'http_results'/f'{RETRY}_POST.json').read_text())
    assert failed['status'] is None and failed['bytes']==0 and failed['error_type']=='URLError'
    assert {p.stem for p in (old/'results').glob('*_C*.json')}==set(REUSED)
    rows={r['batch_id']:r for r in batches()};bound={}
    for batch in REUSED:
        path=old/'results'/(batch+'.json');record=json.loads(path.read_text())
        assert record['kind']=='BULK_CARRIER_NETWORK' and record['status_kind']=='CARRIER_METADATA_ACCEPTED'
        carrier=old/record['carrier_file'];assert digest(carrier)==record['carrier_sha256']
        assert metadata(carrier.read_bytes(),rows[batch])==record['metadata']
        bound[str(path.relative_to(old))]=digest(path)
        bound[str(carrier.relative_to(old))]=digest(carrier)
    derived=list((old/'derived').glob('*.json'));assert len(derived)==896
    for path in derived:
        record=json.loads(path.read_text());assert record['batch_id'] in REUSED
        assert record['mode']=='DERIVED_BULK_SNAPSHOT'
        bound[str(path.relative_to(old))]=digest(path)
    for name in ('RUN_RESULT.json','RUN_INTENT.json','budget.json','failures/VIXCLS.json',f'http_results/{RETRY}_POST.json'):
        bound[name]=digest(old/name)
    # Form metadata and exact saved HTML are bound, cookies remain private.
    for series in ('VIXCLS','VXVCLS'):
        path=old/'results'/('FORM_'+series+'.json');record=json.loads(path.read_text())
        body=old/'local_raw'/series/('FORM_'+series+'_GET.body')
        assert record['passed'] and digest(body)==record['request']['body_sha256']
        assert form(body.read_bytes(),series)==record['metadata']
        bound[str(path.relative_to(old))]=digest(path);bound[str(body.relative_to(old))]=digest(body)
    # Exact complete old file-set seal, including private raw bytes by SHA only.
    return {str(p.relative_to(old)):digest(p) for p in sorted(old.rglob('*')) if p.is_file()}


def reuse(target,binding,old=OLD):
    """Copy evidence byte-for-byte; never fabricate new network receipts."""
    for relative,expected in binding.items():
        if not relative.startswith(('carriers/','results/','derived/')) or relative.startswith('results/FORM_'):continue
        source=old/relative;assert digest(source)==expected
        path=target/relative;path.parent.mkdir(parents=True,exist_ok=True)
        with source.open('rb') as src,path.open('xb') as out:shutil.copyfileobj(src,out)
        assert digest(path)==expected

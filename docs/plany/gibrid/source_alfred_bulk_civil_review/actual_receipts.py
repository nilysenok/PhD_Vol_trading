"""Literal durable transport audit; bodies hashed opaquely, no source cells."""
from hashlib import sha256
from urllib.parse import urlsplit
import json


def audit(root,expected_failed=()):
    intent_paths=list((root/'http_intents').glob('*.json'))
    record_paths=list((root/'http_results').glob('*.json'))
    assert {p.stem for p in intent_paths}=={p.stem for p in record_paths}
    total=0;failed=[];used={}
    for path in record_paths:
        record=json.loads(path.read_text());name=record['request_id'];assert name==path.stem
        series='VXVCLS' if 'VXVCLS' in name else 'VIXCLS'
        raw=root/'local_raw'/series;body=(raw/(name+'.body')).read_bytes()
        assert len(body)==record['bytes'] and sha256(body).hexdigest()==record['body_sha256']
        request=json.loads((raw/(name+'.request.json')).read_text())
        target=urlsplit(request['url']);assert target.scheme=='https' and target.netloc=='alfred.stlouisfed.org'
        assert not target.username and not target.password and not target.fragment
        assert request['method']==record['method'] and sha256(target.path.encode()).hexdigest()==record['path_sha256']
        intent=json.loads((root/'http_intents'/(name+'.json')).read_text())
        assert len(body)<=intent['maximum'];reservation=intent['reservation']
        used[reservation]=used.get(reservation,0)+len(body);total+=len(body)
        if record['error_type'] is None:
            assert record['status'] in (200,302)
            headers=json.loads((raw/(name+'.headers.json')).read_text())
            length=headers.get('Content-Length',headers.get('content-length'))
            assert length is None or int(length)==len(body)
            assert len(body)<=record['body_cap']
        else:failed.append(name)
    assert sorted(failed)==sorted(expected_failed)
    budget=json.loads((root/'budget.json').read_text())
    assert budget['done_bytes']==total and budget['requests']==len(record_paths) and not budget['holds']
    assert set(used)==set(budget['finished'])
    for name,count in used.items():assert budget['finished'][name]['bytes']==count
    assert not list(root.rglob('*.tmp'))
    public=['RUN_INTENT.json','RUN_RESULT.json','budget.json']
    files={str(p.relative_to(root)):sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*.json'))
        if 'local_raw' not in p.parts}
    return dict(attempts=len(record_paths),observed_bytes=total,failed_requests=sorted(failed),
        public_receipt_sha256=files)

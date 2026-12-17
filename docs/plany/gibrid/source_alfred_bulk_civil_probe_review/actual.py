"""Independent actual probe raw replay: no Decimal/float or numeric value output."""
from pathlib import Path
from datetime import date,timedelta,datetime
from hashlib import sha256
from urllib.parse import urlencode
from unittest.mock import patch
import csv,json,re,socket,sys
from ..source_alfred_bulk_civil_probe import admission as A
HERE=Path(__file__).resolve().parent


def verify():
    root=A.HERE/'work';run=json.loads((root/'RUN_RESULT.json').read_text())
    assert run['transport_metadata_complete'] is True,'wait for complete probe'
    grant=A.authorize(A.HERE/'ROOT_NETWORK_GRANT.json')
    assert grant['extended_metadata_diagnostic'] is True
    assert run['attempts']==12 and run['numeric_conversions']==0
    assert run['original_future_criterion_repaired'] is False and run['source_replacement_admitted'] is False
    assert run['source_model_admission'] is False and run['predictor_admission'] is False
    intended=json.loads((root/'RUN_INTENT.json').read_text());assert intended['grant']==grant
    expected={f'{phase}_{s}_{D}' for phase in ('NORMAL','EXTENDED') for s in ('VIXCLS','VXVCLS')
        for D in ('2018-10-05','2018-10-06','2018-10-07')}
    paths={p.stem:p for p in (root/'results').glob('*.json')}
    assert set(paths)==expected and {p.stem for p in (root/'intents').glob('*.json')}==expected
    total=0;summary=[];future=[];times={'NORMAL':[],'EXTENDED':[]}
    for key in sorted(expected):
        p=paths[key];record=json.loads(p.read_text());row=record['row'];response=record['response']
        assert record['accepted'] is True and json.loads((root/'intents'/(key+'.json')).read_text())==row
        D=row['vintage'];assert D in ('2018-10-05','2018-10-06','2018-10-07') and row['series'] in ('VIXCLS','VXVCLS')
        assert row['start']==str(date.fromisoformat(D)-timedelta(days=21))
        assert row['end']==(D if row['phase']=='NORMAL' else '2018-10-08')
        canonical='https://alfred.stlouisfed.org/graph/alfredgraph.csv?'+urlencode(dict(id=row['series'],vintage_date=D,cosd=row['start'],coed=row['end']))
        private=json.loads((root/'local_headers'/(key+'.json')).read_text())
        assert private['requested_url']==private['final_url']==canonical
        assert response['status']==200 and response['error'] is None
        assert response['requested_url_matches_expected'] is True and response['final_url_matches_expected'] is True
        assert response['requested_url_sha256']==response['final_url_sha256']==sha256(canonical.encode()).hexdigest()
        body=(root/'bodies'/(key+'.csv')).read_bytes()
        assert sha256(body).hexdigest()==response['body_sha256'] and len(body)==response['bytes']<=8000
        assert response['observed_body_bytes']==len(body);total+=len(body)
        headers={k.lower():v for k,v in private['headers'].items()};assert 'csv' in headers['content-type'].lower()
        assert 'content-length' not in headers or int(headers['content-length'])==len(body)
        points=list(csv.reader(body.decode('utf-8-sig').splitlines()))
        assert points[0]==['observation_date',row['series']+'_'+D.replace('-','')]
        previous=None;raw=[];bad=[]
        for point in points[1:]:
            assert len(point)==2;observed=date.fromisoformat(point[0]);token=point[1]
            assert row['start']<=str(observed)<=row['end'] and (previous is None or observed>previous)
            previous=observed
            kind='MISSING_TOKEN' if token in ('','.') else 'NUMBER_LIKE_STRING'
            if kind=='NUMBER_LIKE_STRING':assert re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?',token)
            item=dict(observation_date=str(observed),token_kind=kind,token_sha256=sha256(token.encode()).hexdigest());raw.append(item)
            if str(observed)>D and token not in ('','.'):
                bad.append(item);future.append(dict(series=row['series'],vintage=D,**item))
        checked=dict(raw_geometry_verified=True,rows=len(raw),raw_trace=raw,
            original_future_criterion_passed=not bad,future_nonmissing_trace=bad,
            numeric_conversions=0,source_model_admission=False,predictor_admission=False)
        assert record['checked']==checked
        times[row['phase']].append((datetime.fromisoformat(response['started_utc']),datetime.fromisoformat(response['received_utc'])))
        summary.append(dict(key=key,rows=len(raw),future_nonmissing=len(bad),body_sha256=response['body_sha256']))
    assert total==run['observed_body_bytes']<=96012
    assert max(end for start,end in times['NORMAL'])<=min(start for start,end in times['EXTENDED'])
    assert not list(root.rglob('*.tmp')) and not (root/'STOP.json').exists()
    return dict(passed=True,actual_raw_metadata_only=True,attempts=12,observed_body_bytes=total,
        six_normal_before_six_extended=True,summary=summary,future_nonmissing=future,
        numeric_conversions=0,token_values_published=False,source_semantic_admission=False,
        source_replacement_admitted=False,source_model_admission=False,predictor_admission=False,
        original_full_bank_future_gate_remains_FALSE=True,network_calls=0,
        run_result_sha256=sha256((root/'RUN_RESULT.json').read_bytes()).hexdigest())


if __name__=='__main__':
    with patch.object(socket.socket,'connect',side_effect=AssertionError('offline replay only')):result=verify()
    output=HERE/'actual_validation.json'
    if '--check' in sys.argv:assert json.loads(output.read_text())==result
    else:
        assert not output.exists(),'preserve first independent probe replay'
        output.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: independent literal probe raw-metadata replay; no numeric conversions/admission')

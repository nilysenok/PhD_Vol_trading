"""Literal independent metadata replay; all OHLC fields remain opaque bytes."""
from pathlib import Path
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from unittest.mock import patch
import json,re,socket,sys
from ..source_cboe_dated_close_pilot import admission as A
HERE=Path(__file__).resolve().parent


def verify():
    root=A.HERE/'work';report=json.loads((root/'RUN_RESULT.json').read_text())
    assert report['metadata_complete'] is True and report['requests']==report['accepted']==2
    grant=A.authorize(A.HERE/'ROOT_NETWORK_GRANT.json');assert json.loads((root/'RUN_INTENT.json').read_text())['grant']==grant
    assert {p.stem for p in (root/'results').glob('*.json')}=={'VIX','VIX3M'}
    total=0;summary=[]
    for series in ('VIX','VIX3M'):
        record_path=root/'results'/(series+'.json');record=json.loads(record_path.read_text())
        assert record['accepted'] is True;response=record['response'];expected=record['metadata']
        target='https://cdn-api.cboe.com/api/global/us_indices/daily_prices/'+series+'_History.csv'
        private=json.loads((root/'local_raw'/(series+'.headers.json')).read_text())
        assert private['requested_url']==private['final_url']==target
        assert response['status']==200 and response['error'] is None
        assert response['requested_url_matches_expected'] is True and response['final_url_matches_expected'] is True
        assert response['requested_url_sha256']==response['final_url_sha256']==sha256(target.encode()).hexdigest()
        body=(root/'local_raw'/(series+'.body')).read_bytes();total+=len(body)
        assert len(body)==response['bytes']==response['observed_body_bytes']<=1000000
        assert sha256(body).hexdigest()==response['body_sha256']
        headers={k.lower():v for k,v in private['headers'].items()}
        assert headers.get('content-encoding','identity').lower() in ('','identity')
        assert 'content-length' not in headers or int(headers['content-length'])==len(body)
        assert headers['content-type'].split(';')[0].strip().lower() in ('text/csv','application/csv','text/plain','application/octet-stream')
        stream=BytesIO(body);header=stream.readline().rstrip(b'\r\n')
        if header.startswith(b'\xef\xbb\xbf'):header=header[3:]
        assert header==b'DATE,OPEN,HIGH,LOW,CLOSE'
        dates=[];previous=None;old=0;tail=None
        while True:
            position=stream.tell();line=stream.readline()
            if not line:break
            line=line.rstrip(b'\r\n')
            if not line:continue
            separator=line.find(b',');assert separator>=0;token=line[:separator]
            assert re.fullmatch(rb'\d{2}/\d{2}/\d{4}',token)
            observed=datetime.strptime(token.decode('ascii'),'%m/%d/%Y').date().isoformat()
            assert previous is None or observed>previous
            if observed>'2018-12-31':tail=body[position:];break
            previous=observed;assert line[separator+1:].count(b',')==3
            if observed>='2014-01-01':dates.append(observed)
            else:old+=1
        literal=dict(passed=True,series=series,source_scope='CBOE_CANONICAL_DATED_CLOSE_REPLAY_V1',
            header=['DATE','OPEN','HIGH','LOW','CLOSE'],date_format='MM/DD/YYYY',prefix=['2014-01-01','2018-12-31'],
            DEV_dates=dates,DEV_rows=len(dates),pre2014_date_rows=old,
            protected_tail_present=tail is not None,protected_tail_bytes=len(tail) if tail is not None else 0,
            protected_tail_sha256=sha256(tail).hexdigest() if tail is not None else None,
            later_rows_not_parsed=True,price_columns_decoded=False,source_value_conversions=0,
            first_print_certified=False,canonical_EOD_may_revise=True,source_model_admission=False,predictor_admission=False)
        assert literal==expected
        assert json.loads((root/'intents'/(series+'.json')).read_text())==dict(series=series,url=target,method='GET',attempt_number=1)
        summary.append(dict(series=series,body_sha256=response['body_sha256'],bytes=len(body),DEV_rows=len(dates),
            DEV_first=dates[0],DEV_last=dates[-1],DEV_dates_sha256=sha256(json.dumps(dates).encode()).hexdigest(),
            metadata_record_sha256=sha256(record_path.read_bytes()).hexdigest(),protected_tail_sha256=literal['protected_tail_sha256']))
    assert total==report['observed_body_bytes']==697244 and total<=2000002
    assert report['source_value_conversions']==0 and report['price_columns_decoded'] is False
    assert report['source_model_admission'] is False and report['predictor_admission'] is False
    assert not (root/'STOP.json').exists() and not list(root.rglob('*.tmp'))
    return dict(passed=True,actual_metadata_only=True,requests=2,observed_body_bytes=total,series=summary,
        price_columns_decoded=False,source_value_conversions=0,later_numerical_fields_opaque=True,
        first_print_certified=False,canonical_EOD_may_revise=True,ALFRED_failed_gates_unchanged=True,
        source_model_admission=False,predictor_admission=False,network_calls=0,
        run_result_sha256=sha256((root/'RUN_RESULT.json').read_bytes()).hexdigest())


if __name__=='__main__':
    with patch.object(socket.socket,'connect',side_effect=AssertionError('offline metadata replay')):result=verify()
    p=HERE/'RESULT.json'
    if '--check' in sys.argv:assert json.loads(p.read_text())==result
    else:
        assert not p.exists(),'preserve first metadata replay';p.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: independent literal CBOE metadata replay, OHLC decoding0')

"""Independent artificial raw-only six-key probe contract tests."""
from hashlib import sha256
from ..source_alfred_bulk_civil_probe import contract as C
from ..source_alfred_bulk_parity.metadata import ParityStop


def denied(call):
    try:call()
    except (ParityStop,ValueError,UnicodeError):return
    raise AssertionError('invalid probe admitted')


def response(row,data):
    body=('observation_date,'+row['series']+'_'+row['vintage'].replace('-','')+'\n'+data).encode()
    return dict(body=body,requested_url=C.url(row),final_url=C.url(row),status=200,
        headers={'Content-Type':'text/csv'},error=None)


def run():
    normal=C.rows('NORMAL');extended=C.rows('EXTENDED')
    assert len(normal)==len(extended)==6 and len({C.key(r) for r in normal+extended})==12
    assert {r['vintage'] for r in normal}=={'2018-10-05','2018-10-06','2018-10-07'}
    row=normal[0];good=response(row,'2018-09-14,-1\n2018-10-04,0\n2018-10-05,.\n')
    out=C.validate(row,good)
    assert out['numeric_conversions']==0 and out['original_future_criterion_passed'] is True
    assert [r['token_kind'] for r in out['raw_trace']]==['NUMBER_LIKE_STRING','NUMBER_LIKE_STRING','MISSING_TOKEN']
    assert out['raw_trace'][0]['token_sha256']==sha256(b'-1').hexdigest()
    for key,value in (('status',302),('requested_url','https://evil.invalid'),('final_url','https://evil.invalid'),('error','x')):
        denied(lambda key=key,value=value:C.validate(row,{**good,key:value}))
    for data in ('2018-10-08,1\n','2018-10-04,NaN\n','2018-10-04,Inf\n',
        '2018-10-04,bad\n','2018-10-04,1\n2018-10-04,1\n','2018-10-04,1\n2018-10-03,1\n'):
        denied(lambda data=data:C.validate(row,response(row,data)))
    headerbad={**good,'body':good['body'].replace(b'20181005',b'20261217')}
    denied(lambda:C.validate(row,headerbad))
    row=extended[0];out=C.validate(row,response(row,'2018-10-04,0\n2018-10-08,123\n'))
    assert out['original_future_criterion_passed'] is False
    assert out['future_nonmissing_trace'][0]['observation_date']=='2018-10-08'
    assert out['source_model_admission'] is False and out['predictor_admission'] is False
    assert set(out['future_nonmissing_trace'][0])=={'observation_date','token_kind','token_sha256'}
    return dict(passed=True,synthetic_only=True,actual_source_numeric_reads=0,
        extended_future_anomaly_never_admitted=True,normal_window_not_semantic_proof=True,
        raw_token_values_not_serialized=True,network_calls=0)


if __name__=='__main__':print(run())

"""Independent actual authorized DEV CLOSE replay, private values never emitted."""
from pathlib import Path
from hashlib import sha256
from datetime import date,timedelta
from collections import Counter
import json,sys,subprocess
from ..source_cboe_dated_close_dev import admission as A
from .actual_source import parse,pair,counterfactual
HERE=Path(__file__).resolve().parent

def check():
    grant=A.authorize(A.HERE/'ROOT_DEV_VALUE_GRANT.json')
    for name in ('actual_check.py','actual_source.py','actual_synthetic.py'):
        p=HERE/name;assert p.read_bytes()==subprocess.check_output(['git','show','HEAD:'+p.relative_to(A.REPO).as_posix()],cwd=A.REPO),'freeze independent checker first'
    source_result=A.HERE/'ACTUAL_DEV_SOURCE_VALIDATION.json'
    assert source_result.read_bytes()==subprocess.check_output(['git','show','HEAD:'+source_result.relative_to(A.REPO).as_posix()],cwd=A.REPO)
    result=json.loads(source_result.read_text());info=json.loads((A.HERE/'INPUTS.json').read_text());blobs={}
    assert info['prefix']==['2014-01-01','2018-12-31'] and len(info['source_records'])==2
    for r in info['source_records']:
        assert r['series'] in ('VIX','VIX3M') and r['series'] not in blobs
        p=A.REPO/r['body'];raw=p.read_bytes();assert sha256(raw).hexdigest()==r['body_sha256'];blobs[r['series']]=raw
    assert set(blobs)=={'VIX','VIX3M'}  # Both loaded SHA before either independent CLOSE parser.
    parsed={s:parse(blob) for s,blob in blobs.items()};summaries={};audit=[]
    for source in info['source_records']:
        name=source['series'];rows=parsed[name];dates=[str(row.day) for row in rows]
        assert len(rows)==source['DEV_rows'] and sha256(json.dumps(dates).encode()).hexdigest()==source['DEV_dates_sha256']
        statuses=dict(Counter(row.status for row in rows))
        summaries[name]=dict(rows=len(rows),statuses=statuses,all_rows_positive_finite=all(r.status=='POSITIVE_FINITE' for r in rows),numeric_domain_ok=all(r.status in ('POSITIVE_FINITE','SOURCE_MISSING') for r in rows))
        audit.extend(dict(series=name,date=str(row.day),status=row.status,raw_close_sha256=row.raw_sha,canonical_value_sha256=row.canonical_sha) for row in rows)
    assert summaries==result['source_summary'] and audit==result['row_audit']
    calendar=[];counter=0;origin=date(2014,1,1)
    while origin<=date(2018,12,31):
        calendar.append(pair(parsed['VIX'],parsed['VIX3M'],origin))
        for rows in parsed.values():counterfactual(rows,origin);counter+=1
        origin+=timedelta(days=1)
    counts=dict(Counter(row['status'] for row in calendar))
    assert calendar==result['calendar'] and counts==result['paired_status_counts'] and counter==result['prefix_counterfactuals']==3652
    assert result['source_validation_completed'] is True and result['physical_prefix_and_future_mutation_equal'] is True
    assert result['clock_kind']=='CANONICAL_DATED_REPLAY_ASSUMPTION' and result['receipt_or_first_print_certified'] is False
    assert all(result[k] is False for k in ('other_OHLC_decoded','pre2014_or_post2018_CLOSE_decoded','log_or_ratio_computed','source_model_admission','predictor_admission'))
    assert result['network_calls']==result['RussianY_or_forecast_reads']==0 and result['ALFRED_failed_gates_unchanged'] is True
    out=dict(passed=True,actual_DEV_CLOSE_only_verified=True,scope='CBOE_CANONICAL_DATED_CLOSE_REPLAY_V1',prefix=['2014-01-01','2018-12-31'],source_summary=summaries,paired_status_counts=counts,row_audit_rows=len(audit),civil_query_rows=len(calendar),prefix_counterfactuals=counter,source_result_sha256=sha256(source_result.read_bytes()).hexdigest(),inputs_sha256=sha256((A.HERE/'INPUTS.json').read_bytes()).hexdigest(),source_body_sha256={r['series']:r['body_sha256'] for r in info['source_records']},other_OHLC_decoded=False,pre2014_or_post2018_CLOSE_decoded=False,log_or_ratio_computed=False,network_calls=0,RussianY_or_forecast_reads=0,model_qualification=False,model_run_authorized=False,source_model_admission=False,final_admission=False,first_print_certified=False,canonical_EOD_may_revise=True,ALFRED_failed_gates_unchanged=True)
    path=HERE/'actual_validation.json'
    if path.exists():assert json.loads(path.read_text())==out
    else:
        with path.open('x') as stream:json.dump(out,stream,indent=2);stream.write('\n')
    print('PASS independent actual DEV CLOSE source replay; no price literals/otherOHLC/future/model/Y')

if __name__=='__main__':
    if '--actual-root-authorized' not in sys.argv:raise SystemExit('STOP explicit root actual DEV CLOSE replay grant required')
    check()

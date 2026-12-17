"""Source validation only; DEV CLOSE values internal, dates/statuses/hashes public."""
from pathlib import Path
from datetime import date,timedelta
from hashlib import sha256
from collections import Counter
import json,argparse
from . import admission as A
from .reader import read_close_rows,need
from .states import pair,verify_prefix,CLOCK_KIND


def value_sha(value):
    if value is None:return None
    sign,digits,exponent=value.as_tuple();digits=list(digits)
    while len(digits)>1 and digits[-1]==0:digits.pop();exponent+=1
    if not any(digits):sign,digits,exponent=0,[0],0
    return sha256(json.dumps([sign,digits,exponent],separators=(',',':')).encode()).hexdigest()


def run(grant_path):
    grant=A.authorize(grant_path);output=A.HERE/'ACTUAL_DEV_SOURCE_VALIDATION.json'
    need(not output.exists(),'preserve first DEV source-value outcome')
    info=json.loads((A.HERE/'INPUTS.json').read_text());need(info['prefix']==['2014-01-01','2018-12-31'],'fixed DEV prefix')
    for key in ('metadata_audit','pilot_run_result','discovery','scope_decision'):
        need(A.sha(A.REPO/info[key])==info[key+'_sha256'],'metadata chain SHA '+key)
    audit=json.loads((A.REPO/info['metadata_audit']).read_text())
    need(audit.get('passed') is True and audit.get('actual_metadata_only') is True and audit['source_value_conversions']==0,'completed metadata phase')
    inputs=info['source_records'];need(len(inputs)==2 and {r['series'] for r in inputs}=={'VIX','VIX3M'},'exact source pair')
    audited={r['series']:r for r in audit['series']}
    blobs={}
    for r in inputs:
        need(r['body']=='docs/plany/gibrid/source_cboe_dated_close_pilot/work/local_raw/'+r['series']+'.body','fixed private artifact path')
        need(A.sha(A.REPO/r['metadata_record'])==r['metadata_record_sha256'],'metadata record SHA')
        anchor=audited[r['series']]
        need(anchor['body_sha256']==r['body_sha256'] and anchor['metadata_record_sha256']==r['metadata_record_sha256'],'independent metadata identity')
        record=json.loads((A.REPO/r['metadata_record']).read_text())
        need(record['accepted'] is True and record['series']==r['series'] and record['response']['body_sha256']==r['body_sha256'],'primary source identity')
        body=(A.REPO/r['body']).read_bytes()
        need(sha256(body).hexdigest()==r['body_sha256'],'loaded body SHA before ANY CLOSE parsing');blobs[r['series']]=body
    # Both immutable body SHA are proven before either price parser is entered.
    parsed={s:read_close_rows(blob) for s,blob in blobs.items()};summaries={};row_audit=[]
    for r in inputs:
        s=r['series'];rows=parsed[s];dates=[x.date.isoformat() for x in rows]
        need(len(rows)==r['DEV_rows'] and sha256(json.dumps(dates).encode()).hexdigest()==r['DEV_dates_sha256'],'all metadata dates retained')
        statuses=dict(Counter(x.status for x in rows));summaries[s]=dict(rows=len(rows),statuses=statuses,
            all_rows_positive_finite=all(x.status=='POSITIVE_FINITE' for x in rows),
            numeric_domain_ok=all(x.status in ('POSITIVE_FINITE','SOURCE_MISSING') for x in rows))
        for x in rows:row_audit.append(dict(series=s,date=x.date.isoformat(),status=x.status,
            raw_close_sha256=x.raw_close_sha256,canonical_value_sha256=value_sha(x.value)))
    calendar=[];counterfactuals=0;day=date(2014,1,1)
    while day<=date(2018,12,31):
        calendar.append(pair(parsed['VIX'],parsed['VIX3M'],day))
        for rows in parsed.values():verify_prefix(rows,day);counterfactuals+=1
        day+=timedelta(days=1)
    result=dict(source_validation_completed=True,source_scope='CBOE_CANONICAL_DATED_CLOSE_REPLAY_V1',
        prefix=['2014-01-01','2018-12-31'],field='CLOSE',source_summary=summaries,
        paired_status_counts=dict(Counter(r['status'] for r in calendar)),calendar=calendar,row_audit=row_audit,
        prefix_counterfactuals=counterfactuals,physical_prefix_and_future_mutation_equal=True,
        clock_kind=CLOCK_KIND,receipt_or_first_print_certified=False,canonical_EOD_may_revise=True,
        other_OHLC_decoded=False,pre2014_or_post2018_CLOSE_decoded=False,log_or_ratio_computed=False,
        source_model_admission=False,predictor_admission=False,network_calls=0,RussianY_or_forecast_reads=0,
        ALFRED_failed_gates_unchanged=True,inputs_sha256=grant['inputs_sha256'],code_digest=A.code_digest())
    with output.open('x') as out:json.dump(result,out,indent=2);out.write('\n')
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--DEV-value-grant',type=Path);args=parser.parse_args()
    r=run(args.DEV_value_grant)
    print(json.dumps({k:v for k,v in r.items() if k not in ('calendar','row_audit')},indent=2))


if __name__=='__main__':main()

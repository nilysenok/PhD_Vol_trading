"""Independent root-authorized canonical date/ticker projection, never RV/jump/Y."""
from pathlib import Path
from datetime import datetime,date,time,timedelta
from hashlib import sha256
import json,sys
from ..source_s01_canonical_keys import guard as G
HERE=Path(__file__).resolve().parent

def file_sha(path):
    value=sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):value.update(chunk)
    return value.hexdigest()

def check():
    permit,identity,universe=G.authorize();assert permit.token is G.TOKEN
    primary=G.HERE/'KEYS_VERDICT.json';v=json.loads(primary.read_text())
    assert v['passed'] and v['scope']==G.SCOPE and v['completeness']=='AS_STORED_ONLY'
    assert v['columns']==v['decoded_columns']==['date','ticker'] and v['endpoints']==['2016-12-31','2018-12-31']
    assert v['numeric_read_authorized'] is False and v['model_admission'] is False and v['RV_jump_Y_decodes']==0
    assert v['global_null_date_audit'] is False and v['null_dates_not_assigned_to_period'] is True
    source=Path(identity['source_path']);before=source.stat();assert before.st_size==identity['bytes_hashed']
    assert file_sha(source)==identity['source_file_sha256']==v['source_file_sha256']
    names=tuple(universe['names']);assert v['fixed17']==list(names) and len(set(names))==17
    assert sha256(json.dumps(names,separators=(',',':')).encode()).hexdigest()==v['universe_sha256']==universe['universe_sha256']
    assert G.sha(G.ROOT/universe['source_metadata'])==universe['source_metadata_sha256']==v['source_metadata_sha256']
    assert v['source_identity_receipt_sha256']==G.sha(G.HERE/'BYTE_IDENTITY.json') and v['code_digest']==G.code_digest()
    assert v['reader_code_sha256']==G.sha(G.HERE/'reader.py')
    import pyarrow.parquet as pq
    snapshots={};prefixes={}
    for tag,end in [('full','2016-12-31'),('T2019','2018-12-31')]:
        table=pq.read_table(source,columns=['date','ticker'],filters=[('date','>=',datetime(2014,1,1)),('date','<',datetime.fromisoformat(end)+timedelta(days=1))])
        assert table.column_names==['date','ticker'];rows=[];seen=set()
        for item in table.to_pylist():
            d=item['date'];name=item['ticker']
            if isinstance(d,datetime):assert d.tzinfo is None and d==datetime.combine(d.date(),time.min);d=d.date()
            assert isinstance(d,date) and isinstance(name,str) and '2014-01-01'<=str(d)<=end and name in names
            key=str(d),name;assert key not in seen;seen.add(key);rows.append(key)
        rows=tuple(sorted(rows));assert {n for _,n in rows}==set(names);snapshots[tag]=rows
        raw=''.join(d+','+n+'\n' for d,n in rows).encode();csv=b'date,ticker\n'+raw
        record=v['prefixes'][tag];assert record['start']=='2014-01-01' and record['end']==end
        path=G.ROOT/record['keyfile'];assert path==G.HERE/'keys'/(tag+'.csv') and path.read_bytes()==csv
        own=dict(rows=len(rows),keys_sha256=sha256(raw).hexdigest(),first_stored_date=min(d for d,_ in rows),last_stored_date=max(d for d,_ in rows),rows_by_name={n:sum(who==n for _,who in rows) for n in names})
        for key,value in own.items():assert record[key]==value
        assert record['keyfile_sha256']==sha256(csv).hexdigest();prefixes[tag]=dict(record)
    assert snapshots['full']==tuple(k for k in snapshots['T2019'] if k[0]<='2016-12-31')
    after=source.stat();assert (before.st_size,before.st_ino,before.st_mtime_ns)==(after.st_size,after.st_ino,after.st_mtime_ns)
    assert file_sha(source)==identity['source_file_sha256']
    result=dict(passed=True,keys_projection_verified=True,scope=G.SCOPE,completeness='AS_STORED_ONLY',projected_row_scope='STORED_DATED_KEYS_IN_STUDY_DOMAIN',source_verdict_sha256=G.sha(primary),source_file_sha256=identity['source_file_sha256'],source_path=identity['source_path'],source_identity_receipt_sha256=G.sha(G.HERE/'BYTE_IDENTITY.json'),fixed17=list(names),universe_sha256=universe['universe_sha256'],columns=['date','ticker'],prefixes=prefixes,declared_coverage_start='2014-01-01',required_prior_start='2014-01-01',declared_coverage_end={'full':'2016-12-31','T2019':'2018-12-31'},source_completeness_admitted=True,keys_metadata_admitted=True,prior_is_study_domain_declaration=True,global_null_date_audit=False,null_dates_not_assigned_to_period=True,true_market_completeness=False,market_absence_claim=False,actual_delivery_claim=False,historical_machine_ingestion_claim=False,RV_jump_Y_decodes=0,numeric_read_authorized=False,model_admission=False,final_admission=False,old_numeric_content_or_parity_proved=False,code_digest=G.code_digest(),reader_code_sha256=G.sha(G.HERE/'reader.py'))
    output=HERE/'actual_validation.json'
    if output.exists():assert json.loads(output.read_text())==result
    else:
        with output.open('x') as out:json.dump(result,out,indent=2);out.write('\n')
    print('PASS independent canonical stored keys', {k:p['rows'] for k,p in prefixes.items()},'RV/jump/Y0')

if __name__=='__main__':
    if '--actual-root-authorized' not in sys.argv:raise SystemExit('STOP keys-only actual root grant required')
    check()

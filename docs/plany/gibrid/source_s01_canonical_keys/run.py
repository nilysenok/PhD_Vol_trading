"""Root-scoped keys-only projection. No RV/jump/Y/matrix helper imports."""
from pathlib import Path
from hashlib import sha256
import json,argparse
from . import guard as G
from .reader import project,payload,summary,need,ENDS,COLUMNS,START

def byte_sha(path):
    value=sha256()
    with Path(path).open('rb') as stream:
        while True:
            part=stream.read(1024*1024)
            if not part:break
            value.update(part)
    return value.hexdigest()
def run():
    permit,identity,universe=G.authorize()
    need(permit.token is G.TOKEN and permit.scope==G.SCOPE,'STOP_PURPOSE_PERMIT')
    output=G.HERE/'keys';verdict=G.HERE/'KEYS_VERDICT.json'
    need(not output.exists() and not verdict.exists(),'STOP_IMMUTABLE_KEYS_OUTCOME_EXISTS')
    source=Path(identity['source_path']);before=source.stat()
    need(before.st_size==identity['bytes_hashed'] and byte_sha(source)==identity['source_file_sha256'],'STOP_CURRENT_SOURCE_BYTES')
    names=tuple(universe['names']);actual=sha256(json.dumps(names,separators=(',',':')).encode()).hexdigest()
    need(actual==universe['universe_sha256'],'STOP_REGISTERED_UNIVERSE_SHA')
    snapshots={tag:project(source,tag,names) for tag in ENDS}
    need(snapshots['full']==tuple(k for k in snapshots['T2019'] if k[0]<=ENDS['full']),'STOP_NESTED_PREFIX_KEYS')
    after=source.stat();need((before.st_size,before.st_mtime_ns,before.st_ino)==(after.st_size,after.st_mtime_ns,after.st_ino),'STOP_SOURCE_CHANGED_DURING_PROJECTION')
    output.mkdir();prefixes={}
    for tag,keys in snapshots.items():
        data=b'date,ticker\n'+payload(keys);p=output/(tag+'.csv')
        with p.open('xb') as stream:stream.write(data)
        prefixes[tag]=dict(summary(keys),start=START,end=ENDS[tag],keyfile=str(p.relative_to(G.ROOT)),keyfile_sha256=sha256(data).hexdigest())
    result=dict(passed=True,keys_metadata_admitted=True,source_completeness_admitted=True,scope=G.SCOPE,
        completeness='AS_STORED_ONLY',source_path=identity['source_path'],source_file_sha256=identity['source_file_sha256'],
        source_identity_receipt_sha256=G.sha(G.HERE/'BYTE_IDENTITY.json'),fixed17=list(names),universe_sha256=universe['universe_sha256'],
        source_metadata=universe['source_metadata'],source_metadata_sha256=universe['source_metadata_sha256'],
        reader_code_sha256=G.sha(G.HERE/'reader.py'),code_digest=permit.code_digest,columns=COLUMNS,endpoints=list(ENDS.values()),
        declared_coverage_start=START,required_prior_start=START,declared_coverage_end=dict(ENDS),prior_is_study_domain_declaration=True,
        true_market_completeness=False,market_absence_claim=False,actual_delivery_claim=False,historical_machine_ingestion_claim=False,
        old_numeric_content_or_parity_proved=False,source_quality_drop=False,prefixes=prefixes,
        projected_row_scope='STORED_DATED_KEYS_IN_STUDY_DOMAIN',global_null_date_audit=False,null_dates_not_assigned_to_period=True,
        source_helper='models_v2.gl3v.gibrid.screen591.source',availability_policy='DATED_DAILYBAR_REPLAY_V1',availability_is_declared_replay_assumption=True,
        decoded_columns=COLUMNS,RV_jump_Y_decodes=0,numeric_read_authorized=False,model_admission=False)
    with verdict.open('x') as out:json.dump(result,out,indent=2);out.write('\n')
    print('PASS: shared S01 date/ticker AS_STORED prefix projection; no numeric/model grant')
    return result

def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    for flag in ('self-test','preflight','run'):g.add_argument('--'+flag,action='store_true')
    a=p.parse_args()
    if a.self_test:
        from .pure import main as test
        test()
    elif a.preflight:G.authorize()
    else:run()
if __name__=='__main__':
    try:main()
    except G.Stop as e:raise SystemExit(str(e))

"""Artificial shared-key proof fixture; never a source admission artifact."""
from hashlib import sha256
import json
from . import guard as G

def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x))
def install(root,doc):
    names=['ARTIFICIAL_'+str(i) for i in range(17)];metadata=root/'source.csv';metadata.write_text('artificial registration')
    universe=dict(names=names,universe_sha256='b'*64,source_metadata='source.csv',source_metadata_sha256=G.digest(metadata));write(doc/'UNIVERSE.json',universe)
    config=dict(admitted=True,scope='S01_CANONICAL_KEYS_AS_STORED_DEV_ONLY',completeness='AS_STORED_ONLY',**{k:v for k,v in universe.items() if k!='names'},
        source_path=str(root/'ARTIFICIAL_SOURCE.parquet'),source_file_sha256='c'*64,source_identity_receipt_sha256='e'*64,required_prior_start='2014-01-01',declared_coverage_start='2014-01-01',
        declared_coverage_end={'full':'2016-12-31','T2019':'2018-12-31'},independent_verdict='shared/KEYS.json',independent_key_signature='shared/actual.json')
    proof={k:v for k,v in config.items() if k not in ('admitted','independent_verdict','independent_key_signature')}
    proof.update(passed=True,keys_metadata_admitted=True,source_completeness_admitted=True,availability_policy='DATED_DAILYBAR_REPLAY_V1',availability_is_declared_replay_assumption=True,
        source_helper='models_v2.gl3v.gibrid.screen591.source',columns=['date','ticker'],endpoints=['2016-12-31','2018-12-31'],fixed17=names,
        projected_row_scope='STORED_DATED_KEYS_IN_STUDY_DOMAIN',prior_is_study_domain_declaration=True,global_null_date_audit=False,null_dates_not_assigned_to_period=True,
        true_market_completeness=False,market_absence_claim=False,actual_delivery_claim=False,historical_machine_ingestion_claim=False,numeric_read_authorized=False,model_admission=False,RV_jump_Y_decodes=0,prefixes={})
    for tag,end in config['declared_coverage_end'].items():
        p=root/('shared/'+tag+'.csv');p.parent.mkdir(exist_ok=True);p.write_text('date,ticker\n'+''.join('2014-06-09,'+n+'\n' for n in names))
        proof['prefixes'][tag]=dict(rows=17,keys_sha256='d'*64,keyfile_sha256=G.digest(p),keyfile=str(p.relative_to(root)),start='2014-01-01',end=end)
    write(root/config['independent_verdict'],proof)
    signature=dict(passed=True,keys_projection_verified=True,scope=config['scope'],projected_row_scope='STORED_DATED_KEYS_IN_STUDY_DOMAIN',global_null_date_audit=False,null_dates_not_assigned_to_period=True,
        source_identity_receipt_sha256=config['source_identity_receipt_sha256'],source_verdict_sha256=G.digest(root/config['independent_verdict']),source_file_sha256=proof['source_file_sha256'],completeness='AS_STORED_ONLY',
        fixed17=names,universe_sha256=universe['universe_sha256'],columns=['date','ticker'],RV_jump_Y_decodes=0,numeric_read_authorized=False,model_admission=False,
        market_absence_claim=False,actual_delivery_claim=False,prefixes=proof['prefixes'])
    write(root/config['independent_key_signature'],signature)
    config['independent_verdict_sha256']=G.digest(root/config['independent_verdict']);config['independent_key_signature_sha256']=G.digest(root/config['independent_key_signature'])
    write(doc/'SOURCE_COVERAGE.json',config)
    return doc/'SOURCE_COVERAGE.json',root/config['independent_verdict'],root/config['independent_key_signature']

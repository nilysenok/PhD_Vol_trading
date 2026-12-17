"""Primary owns only permitted S01 DEV inputs; never opens oracle payloads."""
from hashlib import sha256
import json
from .guard import require,DOC,ROOT,ENDS,Stop,expected_keys

def runtime(permit):
    require(permit)
    from .coverage import verify_source_bytes
    verify_source_bytes(permit)
    import numpy as np
    import pandas as pd
    from models_v2.gl3v.gibrid import own_lj_core as old
    from models_v2.gl3v.gibrid.own_lj_prod_model import FrozenLJ
    from models_v2.gl3v.gibrid.screen591 import source
    from models_v2.gl3v.gibrid.own_lj_io import store,manifest
    from ..civil_provider_production_runtime.adapter import replay
    from ..civil_provider_production_runtime.source import packet,Queue,Manifest
    from ..civil_provider_production_runtime.provider import Provider
    from ..civil_provider_production_runtime.sessions import Sessions
    from ..civil_provider_production_runtime.clock import Policy
    return dict(np=np,pd=pd,old=old,Model=FrozenLJ,source=source,store=store,manifest=manifest,
        replay=replay,packet=packet,Queue=Queue,Manifest=Manifest,Provider=Provider,Sessions=Sessions,Policy=Policy,sha256=sha256)

def run(permit):
    api=runtime(permit);np,pd=api['np'],api['pd']
    from .capture import CaptureFactory,Exporter
    output=DOC/'data'
    if output.exists() and any(output.iterdir()):raise Stop('STOP_REFUSE_PRIMARY_OVERWRITE')
    output.mkdir(exist_ok=True)
    universe=json.loads((DOC/'UNIVERSE.json').read_text());names=tuple(universe['names']);records=[];branches=[]
    def emit(key,arrays):
        records.append(dict(key=key,**api['store'](output/(key+'.npz'),arrays,False)))
        print('WRITE '+key,flush=True)
    for tag,end,year in ENDS:
        require(permit);frame=api['source'](end).sort_values(['ticker','date']).copy()
        if tuple(sorted(frame.ticker.unique()))!=names or frame.date.max()>pd.Timestamp(end):raise Stop('STOP_SOURCE_SCOPE_UNIVERSE')
        coverage=json.loads((DOC/'SOURCE_COVERAGE.json').read_text())
        proof=json.loads((ROOT/coverage['independent_verdict']).read_text())
        keys=sorted((str(pd.Timestamp(d).date()),str(n)) for d,n in zip(frame.date,frame.ticker))
        key_sha=sha256(''.join(d+','+n+'\n' for d,n in keys).encode()).hexdigest()
        if len(keys)!=proof['prefixes'][tag]['rows'] or key_sha!=proof['prefixes'][tag]['keys_sha256']:raise Stop('STOP_NUMERIC_HELPER_KEYS_DIFFER_FROM_SHARED_PROOF')
        raw=[(pd.Timestamp(r.date).date(),r.ticker,float(r.rv),float(r.jump)) for r in frame.itertuples(index=False)]
        snapshot=sha256(json.dumps([(str(d),n,rv.hex(),j.hex()) for d,n,rv,j in raw],separators=(',',':')).encode()).hexdigest()
        packets=[api['packet'](d,n,rv,j,'S01_DEV_DATED_BAR_V1',snapshot) for d,n,rv,j in raw]
        manifest=api['Manifest'](names,snapshot,api['Policy'].DATED,{(p.receipt.day,p.receipt.name):p.receipt.body_sha256 for p in packets})
        coverage=json.loads((DOC/'SOURCE_COVERAGE.json').read_text())
        prior_start=pd.Timestamp(coverage['required_prior_start']).date()
        provider=api['Provider'](tag,names,universe['universe_sha256'],manifest,prior_start)
        sessions=api['Sessions'](names,{n:tuple(sorted(d for d,t,_,_ in raw if t==n)) for n in names},
            pd.Timestamp(coverage['declared_coverage_start']).date(),pd.Timestamp(end).date(),snapshot)
        factory=CaptureFactory(api,tag,year,names);sink=Exporter(api,frame,tag,year,names,factory,emit)
        from models_v2.gl3v.gibrid.own_lj_prod_driver import schedule
        plan=schedule(tag);selected=[]
        for b,phase in plan:
            selected.append((b,phase))
            if b==str(year):break
        result=api['replay'](provider,api['Queue'](packets),sessions,sink,blocks=selected,model_factory=factory)
        sink.finish()
        audit=dict(policy='DATED_DAILYBAR_REPLAY_V1',historical_machine_ingestion_claim=False,
            barriers=provider.audit,teachers=result['teachers'].audit,event_order=result['journal'],
            issue_ledger_sha256=provider.engine.ledger.digest(),row_manifest_sha256=manifest.sha256,session_clock_sha256=sessions.sha256)
        audit_path=output/(tag+'_clock_teacher_audit.json');audit_path.write_text(json.dumps(audit,indent=2)+'\n')
        branches.append(dict(branch=tag,endpoint=end,request_count=len(provider.engine.ledger.entries()),audit_sha256=sha256(audit_path.read_bytes()).hexdigest()))
    if {r['key'] for r in records}!=expected_keys() or len(records)!=54:raise Stop('STOP_EXACT_DEV54')
    api['manifest'](output/'manifest.json',dict(scope='PRODUCTION_DATED_ROUTER_DEV_PARITY_ONLY',purpose_seal=permit.lock_sha256,
        availability_policy='DATED_DAILYBAR_REPLAY_V1',records=records,branches=branches,keys=54,selected_matrices=216,
        metrics_computed=0,final_panels_read=0,oracle_as_input=False,real_sealed_FrozenLJ_audit_factory=True),False)

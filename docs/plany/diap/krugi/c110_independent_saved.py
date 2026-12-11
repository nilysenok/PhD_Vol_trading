"""Own full saved-evidence verifier; no loader, source producer, fit or execution."""
import json
import math
from pathlib import Path
import pandas as pd
from c104_artifacts import verify_table,file_sha,within
from c110_independent_stage import verify_inventory
from c110_independent_saved_source import verify as source_verify
from c110_independent_saved_papers import verify as paper_verify
from c110_independent_saved_models import verify as model_verify
from c110_independent_saved_trace import verify as trace_verify
from c107_independent_metrics import metrics as money_metrics


def fail(ok,message):
    if not ok:raise ValueError(message)


def scalar(actual,expected,path='metrics'):
    if isinstance(expected,dict):
        fail(set(actual)==set(expected),'saved financial schema mismatch '+path)
        for key,value in expected.items():scalar(actual[key],value,path+'/'+key)
    elif isinstance(expected,(int,float)) and not isinstance(expected,bool):
        fail((math.isnan(expected) and math.isnan(actual)) or math.isclose(actual,expected,rel_tol=0,abs_tol=1e-10),'saved financial scalar mismatch '+path)
    else:fail(actual==expected,'saved scalar mismatch '+path)


def frames(root,view):
    return {name:verify_table(root,record) for name,record in view['artifacts'].items()}


def verify_selected(out):
    root=Path(out);result=verify_inventory(root);scientific=[]
    events=[json.loads(line) for line in (root/'lifecycle.jsonl').read_text().splitlines()]
    provenance=json.loads((root/'provenance.json').read_text())['provenance']
    archive=[row for row in events if row['status']=='SOURCE_ARCHIVE']
    fail(len(archive)==1,'complete immutable source/fact archive required')
    from c105_savedrates import archived_actions,verify_rate_view
    actions=archived_actions(root,provenance,archive[0]['artifacts'])
    for event in events:
        if event['status']!='SUCCESS':continue
        manifest=json.loads(within(root,event['manifest']).read_text());name=event['name']
        for key,view in manifest['views'].items():
            tables=frames(root,view);rate=tables['rate']
            from c105_rates import BASE_VERSION,VIEW
            verify_rate_view(root,view,BASE_VERSION if key.startswith('original_') else VIEW,provenance,actions)
            market=dict(bumagi=sorted(tables['positions'].ticker.unique()),stavka=pd.Series(rate.rate.to_numpy(float),index=pd.DatetimeIndex(rate.date)))
            scalar(view['metrics'],money_metrics(market,tables,manifest['strategy']))
            if name.startswith('control'):continue
            checked=source_verify(tables,name[:2],view['metadata']['input_bar_inventory']);raw=checked.pop('raw')
            from c104_provenance import selected_digest
            fields=('vremya','open','high','low','close','volume','div','zapret_div')
            digest=selected_digest({t:b[[k for k in fields if k in b]] for t,b in sorted(raw.items())})
            fail(digest==view['metadata']['source_digest']==provenance['candidate_raw_digest'],'sealed raw/source provenance mismatch')
            snapshots={}
            if name.endswith('3'):fail(tables['model_states'].empty,'M3 fabricated learned model')
            else:
                checked.update(paper_verify(tables,raw));snapshots=model_verify(tables,name)
                calendar=pd.DatetimeIndex(sorted(set().union(*(set(pd.DatetimeIndex(b.vremya).normalize()) for b in raw.values()))))
                normalized_rate=pd.DataFrame(dict(date=market['stavka'].index.to_numpy(),rate=market['stavka'].to_numpy(float)))
                expected=selected_digest(dict(raw=view['metadata']['source_digest'],rates=normalized_rate,global_calendar=calendar.to_numpy()))
                fail(view['metadata']['teacher_input_digest']==expected,'teacher input rate/calendar/raw identity mismatch')
            ids={str(year):s['model_id'] for year,s in snapshots.items()}
            fail(view['metadata']['model_snapshot_ids']==ids,'model metadata inventory mismatch')
            checked.update(trace_verify(tables,raw,snapshots,name));scientific.append(dict(name=name,**checked))
    fail(len(scientific)==6,'missing scientific centre')
    return dict(result,scientific=scientific,policy_fit_calls=0,actual_market_reads=0)


def verify(out):
    root=Path(out);authorization=json.loads((root/'authorization.json').read_text())
    fail(authorization['parent_go']=='C110_ROOT_GO','missing separate root authorization')
    fail(file_sha(root/'synthetic_proof.json')==authorization['proof_sha256'],'archived proof SHA mismatch')
    proof=json.loads((root/'synthetic_proof.json').read_text())
    fail(proof['status']=='PASS' and proof['check']['returncode']==0 and proof['environment']==authorization['environment'],'invalid archived synthetic evidence')
    start=json.loads((root/'bootstrap_START.json').read_text());end=json.loads((root/'bootstrap_SUCCESS.json').read_text())
    fail(start==dict(status='START',stage='bounded_inputs',proof_sha256=authorization['proof_sha256']) and end==dict(status='SUCCESS',actual_callbacks=8) and not (root/'bootstrap_ERROR.json').exists(),'failed/incomplete input bootstrap')
    return verify_selected(root/'selected')

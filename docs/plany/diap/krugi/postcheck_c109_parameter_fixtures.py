"""Generated-only adapter/source fixtures; never reads actual trading OUT."""
import copy
import json
from pathlib import Path
import shutil
import pandas as pd
from postcheck_c109_parameter_context import canonical,sha

ROOT=Path(__file__).resolve().parents[4]


def tiny_view():
    cutoff=pd.Timestamp('2015-07-01');clock=pd.Timestamp('2015-07-03 12:00')
    campaigns=pd.DataFrame([dict(ticker='AFLT',campaign=1,sample_id='unit',model_id='july',
        fit_cutoff=cutoff,group=0,signal_bar=4,signal_time=clock,parameter=150000.,lower=99.)])
    opp=pd.DataFrame([dict(sample_id='unit',ticker='AFLT',signal_bar=4,signal_time=clock,parameter=150000)])
    fit=pd.DataFrame([dict(model_id='july',fit_cutoff=cutoff,group=0,year=2015,parameter=150000)])
    tables=dict(campaigns=campaigns,opportunities=opp,model_fits=fit)
    bindings=dict(original_integrity_verified=True,context_sha256='generated',
        manifest_binding=dict(path='generated_manifest',sha256='generated'),
        artifact_records={k:dict(path=k+'.parquet',sha256='generated',rows=len(v)) for k,v in tables.items()})
    return tables,dict(parameter=150000),bindings


def source_maps():
    from c109_independent_proof import bindings
    return bindings()


def synthetic_original(out,bindings):
    from c104_provenance import target_snapshot
    from c105_rates import proof
    out=Path(out);out.mkdir();artifacts={}
    for i,(name,digest) in enumerate(dict(bindings['code_sha256'],**bindings['contract_sha256']).items()):
        relative='sources/'+str(i)+'_'+Path(name).name;path=out/relative
        path.parent.mkdir(exist_ok=True);shutil.copyfile(ROOT/name,path)
        artifacts[name]=dict(path=relative,sha256=digest)
    auth=dict(parent_go='GENERATED_CONTEXT_ONLY',synthetic=dict(bindings,status='PASS',synthetic_guard_fixture=True))
    path=out/'sources/authorization.json';path.write_text(canonical(auth))
    artifacts['synthetic_proof']=dict(path='sources/authorization.json',sha256=sha(path))
    provenance=dict(bindings,synthetic=True,authorization=auth,round='C109',
        paper_namespace='c109_counterfactual_unit_excess_and_day_utility',policy_years=list(range(2015,2022)),
        target_csv=target_snapshot(ROOT/'docs/plany/diap/celi_chestnyj.csv'),rate_view=proof())
    (out/'provenance.json').write_text(canonical(dict(provenance=provenance)))
    (out/'lifecycle.jsonl').write_text(canonical(dict(status='SOURCE_SNAPSHOTS',artifacts=artifacts))+'\n')
    return out


def context_pair(tmp_path):
    from postcheck_c109_parameter_run import qualification
    from postcheck_c109_parameter_context import prepare_context
    native=source_maps();a=synthetic_original(tmp_path/'own',native);b=synthetic_original(tmp_path/'author',native)
    return prepare_context(a,b,tmp_path/'context',qualification(native['environment']))


def source_preflight(context,folder):
    import subprocess,sys
    folder=Path(folder);file=folder/'context_argument.json';file.write_text(canonical(context))
    code="""import json,sys
from pathlib import Path
c=json.loads(Path(sys.argv[1]).read_text());sys.path.insert(0,c['overlay'])
from postcheck_c109_parameter_context import verify_context
from postcheck_c109_parameter_packages import initialize,module_audit
verify_context(c);initialize(c)
from c109_saved import source_proof
for r in c['roles'].values():
 p=r['provenance'];e=[json.loads(s) for s in (Path(r['root'])/'lifecycle.jsonl').read_text().splitlines()]
 source_proof(Path(r['root']),p,e,True)
module_audit(c);verify_context(c);print('PINNED_SOURCE_CONTEXT_PASS')
"""
    return subprocess.run([sys.executable,'-I','-B','-S','-c',code,str(file)],
        capture_output=True,text=True,cwd=folder)


def rate_fixture():
    from c105_rates import CORRECTIONS,adjust_nominal,proof,VIEW
    entries={pd.Timestamp('2014-01-01'):.055}
    for start,end,old,corrected,effective in CORRECTIONS:
        entries[pd.Timestamp(start)-pd.Timedelta(days=1)]=corrected/100.
        entries[pd.Timestamp(start)]=old/100.;entries[pd.Timestamp(effective)]=old/100.
    base=pd.Series(entries,dtype=float).sort_index();adjusted=adjust_nominal(base)
    calendar=pd.date_range(base.index[0],'2015-01-05')
    evidence=dict(rate_base_nominal=base,rate_adjusted_nominal=adjusted,
        rate_base_calendar=base.reindex(calendar).ffill(),rate_adjusted_calendar=adjusted.reindex(calendar).ffill())
    return evidence,proof(),VIEW


def qualified_callbacks():
    import numpy as np
    from c109_independent_fixtures import small_market
    from c109_independent_pipeline import central_result
    from c109_independent_book import assemble
    from c109_independent_rates import attach
    from c107_book import prepare_market_boundary
    from c109_inputs import input_proof
    from c109_independent_stage import NAMES,VIEWS
    from c109_persistence import calendar_table
    from c105_rates import BASE_VERSION
    market=prepare_market_boundary(small_market());rates,proof,view_id=rate_fixture()
    market.update(stavka=rates['rate_adjusted_calendar'],c105_rate_evidence=rates,
        c105_rate_proof=proof,c105_rate_view=view_id)
    functions={n:lambda n=n:central_result(market,n,years=range(2015,2022)) for n in NAMES}
    def control():
        views={}
        for key in VIEWS:
            m=dict(market,c105_rate_view=BASE_VERSION if key.startswith('original_') else view_id)
            if key.startswith('original_'):m['stavka']=rates['rate_base_calendar']
            tables=assemble(m,{t:np.zeros(len(b)) for t,b in m['bary'].items()})
            tables['source_calendar']=calendar_table(m)
            v=dict(tables=tables,metadata=dict(input_arrays=input_proof(m),synthetic_reference='injected cash'),market=m)
            views[key]=attach(v)
        return dict(views=views)
    functions.update(control_S5=control,control_S6=control)
    return functions,market


def qualified_generated_pair(tmp_path):
    from c104_provenance import selected_digest,target_snapshot
    from c109_inputs import input_proof
    from c109_independent_archive import archive
    import c109_independent_stage as own
    import c109_stage as author
    native=source_maps();functions,market=qualified_callbacks()
    auth=dict(parent_go='GENERATED_CONTEXT_ONLY',synthetic=dict(native,status='PASS',synthetic_guard_fixture=True))
    selected={k:selected_digest(v) for k,v in market['c105_rate_evidence'].items()}
    p=dict(native,synthetic=True,authorization=auth,round='C109',
        paper_namespace='c109_counterfactual_unit_excess_and_day_utility',policy_years=list(range(2015,2022)),
        target_csv=target_snapshot(ROOT/'docs/plany/diap/celi_chestnyj.csv'),
        selected_sources=selected,rate_view=dict(market['c105_rate_proof'],selected_hashes=selected),
        input_arrays={k:input_proof(dict(market,stavka=market['c105_rate_evidence']['rate_base_calendar'])
            if k=='original' else market) for k in ('full','standard','original')})
    outputs={}
    for role,runner in (('independent',own),('author',author)):
        out=tmp_path/role;outputs[role]=out
        runner.run_stage(out,functions,p,role=role,archive=lambda store:archive(store,p,auth))
    return outputs,native['environment']

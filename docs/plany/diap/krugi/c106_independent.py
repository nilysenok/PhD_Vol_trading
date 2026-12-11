"""Independent fixed C1068-callback RUN, gated separately from all toys."""
import argparse
import hashlib
import json
import os
import signal
from pathlib import Path
import sys
import uuid
import numpy as np
import pandas as pd
import c104_independent_book as B
import c106_independent_book as M
from c105_independent import load_and_validate

ROOT=Path(__file__).resolve().parents[4]
NAMES=('S5-1','S5-2','S5-3','S6-1','S6-2','S6-3')


def input_provenance(markets,operations):
    from c106_provenance import provenance,source_closure
    result=provenance(*markets,operations)
    paths=source_closure([Path(__file__),Path(M.__file__)])
    result['independent_code_sha256']={str(p.relative_to(ROOT)):B.sha(p) for p in paths}
    return result,paths


def start(out,name,strategy,run_id,digest,registry=None):
    from c106_registry import append_start
    entry=dict(attempt_id=uuid.uuid4().hex,run_id=run_id,provenance_sha256=digest)
    B.write(out/'outcomes.jsonl',dict(name=name,strategy=strategy,status='START',**entry),append=True)
    registry=ROOT/'docs/plany/diap/cel' if registry is None else Path(registry)
    append_start(registry/f'prosmotry_c106_independent_{strategy}.csv','independent_'+name,
                 'fixed reproduction; no new idea',entry)
    return entry


def primary(m,control,strategy):
    rules={'sharpe>=1.5':m['sharpe_ew']>=1.5,
        'all_years>0':all(np.isfinite(v) and v>0 for v in m['years'].values()),
        'measure<=control':m['mera']<=control['mera'],
        'drawdown>=control':m['prosadka_pct']>=control['prosadka_pct'],
        'without_best5':m['without_best5']>=(.7 if strategy=='S5' else 1.)}
    return dict(passed=all(rules.values()),conditions=rules)


def failure_record(out,name,entry,error):
    files={}
    for path in out.rglob('*'):
        if not path.is_file() or path.name=='outcomes.jsonl':continue
        with path.open('rb') as f:os.fsync(f.fileno())
        files[str(path.relative_to(out))]=B.sha(path)
    status='INTERRUPTED' if isinstance(error,(KeyboardInterrupt,SystemExit)) else 'ERROR'
    prefix=(out/'outcomes.jsonl').read_bytes()
    record=dict(name=name,status=status,message=str(error),files=files,
                lifecycle_prefix_size=len(prefix),lifecycle_prefix_sha256=hashlib.sha256(prefix).hexdigest(),**entry)
    path=out/('failure_'+entry['attempt_id']+'.json');B.write(path,record)
    B.write(out/'outcomes.jsonl',dict(record,failure_manifest=path.name,failure_sha256=B.sha(path)),append=True)


def calculate(out,authorization):
    from c104_reproduce import operations
    B.write(out/'RUN_START.json',dict(authorization=authorization,
        scope='six own fixed policies, four dual sources and two controls/fourviews'))
    markets=load_and_validate();full,standard,original,_=markets
    ops=operations();record,closure=input_provenance(markets,ops)
    B.write(out/'provenance.json',record);digest=B.sha(out/'provenance.json')
    folder=out/'sources';folder.mkdir(exist_ok=False)
    for i,p in enumerate(closure):(folder/f'{i}_{p.name}').write_bytes(p.read_bytes())
    callbacks={};run_id=uuid.uuid4().hex;cache=None
    for name in ['control_S5','control_S6']+list(NAMES):
        s=name[-2:] if name.startswith('control') else name[:2]
        entry=start(out,name,s,run_id,digest)
        try:
            if name.startswith('control'):value=M.controls(full,standard,original,ops[s],s,out/name)
            else:
                if cache is None:cache=M.Cache(out/'source_cache')
                value=M.centre(full,name,out/name,cache)
            callbacks[name]=value
            B.write(out/'outcomes.jsonl',dict(name=name,status='SUCCESS',**entry),append=True)
            print('OWN',name,{v:item['metrics']['sharpe_ew'] for v,item in value['views'].items()},flush=True)
        except BaseException as e:
            failure_record(out,name,entry,e)
            raise
    assert input_provenance(markets,ops)[0]==record,'Frozen code/inputs/goals changed'
    gates={name:primary(value['views']['primary']['metrics'],callbacks['control_'+name[:2]]['views']['normalized_cut_fullraw']['metrics'],name[:2]) for name,value in callbacks.items() if not name.startswith('control')}
    B.write(out/'result.json',dict(status='OWN_COMPLETE',callbacks=callbacks,primary=gates))
    files=[p for p in out.rglob('*') if p.is_file()]
    for p in files:
        with p.open('rb') as f:os.fsync(f.fileno())
    B.write(out/'artifact_manifest.json',{str(p.relative_to(out)):B.sha(p) for p in files})


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--author-run',type=Path)
    p.add_argument('--check',action='store_true');p.add_argument('--parent-go');p.add_argument('--synthetic-proof',type=Path)
    a=p.parse_args();sys.path.insert(0,str(ROOT/'scripts/diap'))
    if not a.check:
        if a.out.exists():raise FileExistsError(a.out)
        from c106_reproduce import proof_guard
        from c106_provenance import source_closure
        auth=proof_guard(a.parent_go,a.synthetic_proof)
        for path in source_closure([Path(__file__)]):
            if auth['synthetic']['code_sha256'].get(str(path.relative_to(ROOT)))!=B.sha(path):
                raise PermissionError('Missing current own source binding: '+str(path))
        a.out.mkdir(parents=True,exist_ok=False)
        previous=signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt('SIGTERM')))
        try:calculate(a.out,auth)
        except BaseException as e:B.write(a.out/'RUN_ERROR.json',dict(message=str(e)));raise
        finally:signal.signal(signal.SIGTERM,previous)
    B.verify_own(a.out)
    if a.author_run and (a.author_run/'selected/result.json').is_file():
        from c106_independent_compare import compare
        print(json.dumps(compare(a.out,a.author_run)),flush=True)
    else:print('OWN sealed; author comparison deferred; no repeated RUN',flush=True)


if __name__=='__main__':main()

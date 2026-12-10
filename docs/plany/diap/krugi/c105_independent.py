"""Independent fixed C105 RUN; no real data without current proof + parent GO."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import uuid
import numpy as np
import pandas as pd
import c104_independent_book as B
from c105_independent_context import prepare
from c105_independent_signals import generate
from c105_independent_execution import simulate

PARAMETERS = {'S5-1':.5,'S5-2':.9,'S5-3':120,'S6-1':.1,'S6-2':.1,'S6-3':.5}
ROOT = Path(__file__).resolve().parents[4]


def persisted(frame):
    from c104_artifacts import canonical
    result = frame.copy()
    for column in result.select_dtypes(include='object'):
        result[column] = result[column].map(lambda v:canonical(v) if isinstance(v,(dict,list,tuple,np.ndarray)) else v)
    return result


def centre(market,name,location,contexts):
    location.mkdir(exist_ok=False)
    made = generate(contexts,name,PARAMETERS[name]);executed = simulate(contexts,made)
    for ticker,generated in made.items():
        paper = generated['paper']
        for key in ('events','states','fits','selected_labels'):
            persisted(generated[key]).to_parquet(location/f'{ticker}_{key}.parquet',index=False)
        for key in ('ledger','campaigns','decisions','stops','exit_peers'):
            persisted(executed[ticker][key]).to_parquet(location/f'{ticker}_{key}.parquet',index=False)
        labels,transitions,nodes = [],[],[]
        for e in paper:
            identity = '|'.join(e['episode_id']);common = dict(episode_id=identity,label_end=e['label_end'],namespace='counterfactual_gross_price')
            labels.append(dict(common,**{k:v for k,v in e.items() if k not in ('episode_id','label_end','nodes','transitions')}))
            transitions.extend(dict(common,**x) for x in e['transitions'])
            nodes.extend(dict(common,**x) for x in e['nodes'])
        for key,rows in [('paper_labels',labels),('paper_transitions',transitions),('paper_nodes',nodes)]:
            persisted(pd.DataFrame(rows)).to_parquet(location/f'{ticker}_{key}.parquet',index=False)
    positions = {t:run['position'] for t,run in executed.items()}
    return dict(views={'primary':B.money_view(market,positions,location/'primary',name[:2])})


def load_and_validate():
    from c105_inputs import load_markets
    from c105_independent_rates import apply
    import c_dannye as D
    full,standard,original,sources = load_markets()
    own = apply(sources['rate_base_nominal'])
    other = sources['rate_adjusted_nominal']
    assert own.index.equals(other.index) and np.array_equal(own.to_numpy().view('u8'),other.to_numpy().view('u8'))
    for market in (standard,full):
        index = market['stavka'].index
        calculated = D._v_kalendar(own,index[0],index[-1])
        assert calculated.equals(market['stavka'])
        market['stavka'] = calculated.copy(deep=True)
    assert len(full['bary']) == 17 and max(b.vremya.max() for b in full['bary'].values()) < pd.Timestamp('2021-12-31')
    return full,standard,original,sources


def provenance(markets,operations):
    from c105_provenance import provenance as shared,source_closure
    value = shared(*markets,operations)
    own = source_closure([Path(__file__)])
    value['independent_code_sha256'] = {str(p.relative_to(ROOT)):B.sha(p) for p in own}
    return value,own


def start(out,name,strategy,run_id,digest):
    from c105_registry import append_start
    entry = dict(attempt_id=uuid.uuid4().hex,run_id=run_id,provenance_sha256=digest)
    B.write(out/'outcomes.jsonl',dict(name=name,strategy=strategy,status='START',**entry),append=True)
    append_start(ROOT/f'docs/plany/diap/cel/prosmotry_c105_independent_{strategy}.csv',
                 'independent_'+name,'fixed reproduction; no new idea',entry)
    return entry


def calculate(out,authorization,author_run):
    from c104_reproduce import operations
    B.write(out/'RUN_START.json',dict(authorization=authorization,scope='six fixed centres + two controls/four fixed views'))
    markets = load_and_validate();full,standard,original,_ = markets
    operations_ = operations();record,closure = provenance(markets,operations_)
    B.write(out/'provenance.json',record);digest = B.sha(out/'provenance.json')
    folder = out/'sources';folder.mkdir()
    for i,source in enumerate(closure):(folder/f'{i}_{source.name}').write_bytes(source.read_bytes())
    contexts = None;callbacks = {};run_id = uuid.uuid4().hex
    for name in ['control_S5','control_S6']+list(PARAMETERS):
        strategy = name[-2:] if name.startswith('control') else name[:2]
        entry = start(out,name,strategy,run_id,digest)
        try:
            if name.startswith('control'):
                result = B.controls(full,standard,original,operations_[strategy],strategy,out/name)
            else:
                if contexts is None:contexts = {t:prepare(b) for t,b in full['bary'].items()}
                result = centre(full,name,out/name,contexts)
            callbacks[name] = result
            B.write(out/'outcomes.jsonl',dict(name=name,status='SUCCESS',**entry),append=True)
            print('OWN',name,{v:item['metrics']['sharpe_ew'] for v,item in result['views'].items()},flush=True)
        except BaseException as error:
            B.write(out/'outcomes.jsonl',dict(name=name,status='INTERRUPTED' if isinstance(error,KeyboardInterrupt) else 'ERROR',message=str(error),**entry),append=True)
            raise
    assert provenance(markets,operations_)[0] == record
    B.write(out/'result.json',dict(status='OWN_COMPLETE',callbacks=callbacks))
    if author_run and (author_run/'selected/result.json').exists():B.compare_saved(out,author_run,out/'comparison.json')
    else:B.write(out/'comparison_pending.json',dict(status='DEFERRED',reason='own completed before author saved comparison'))
    files = [p for p in out.rglob('*') if p.is_file()]
    for p in files:
        with p.open('rb') as stream:os.fsync(stream.fileno())
    B.write(out/'artifact_manifest.json',{str(p.relative_to(out)):B.sha(p) for p in files})


def main():
    p = argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--author-run',type=Path)
    p.add_argument('--check',action='store_true');p.add_argument('--parent-go');p.add_argument('--synthetic-proof',type=Path)
    a = p.parse_args();sys.path.insert(0,str(ROOT/'scripts/diap'))
    if a.check:
        B.verify_own(a.out)
        if a.author_run:print(B.compare_saved(a.out,a.author_run),flush=True)
        return
    if a.out.exists():raise FileExistsError(a.out)
    from c105_reproduce import proof_guard
    authorization = proof_guard(a.parent_go,a.synthetic_proof)
    from c105_provenance import source_closure
    bindings = authorization['synthetic']['code_sha256']
    for path in source_closure([Path(__file__)]):
        relative = str(path.relative_to(ROOT))
        if bindings.get(relative) != B.sha(path):
            raise PermissionError('Independent current-source proof missing: '+relative)
    a.out.mkdir(parents=True,exist_ok=False)
    try:calculate(a.out,authorization,a.author_run)
    except BaseException as e:B.write(a.out/'RUN_ERROR.json',dict(error=str(e)));raise


if __name__ == '__main__':main()

"""Own C110 guarded production entrypoint; no historical read before root GO."""
import argparse
import csv
import json
from pathlib import Path
from c104_artifacts import durable_json,canonical,file_sha

ROOT=Path(__file__).resolve().parents[4]


def operations(path=None):
    path=ROOT/'docs/plany/diap/cel/reestr.csv' if path is None else Path(path)
    found={}
    with path.open() as stream:
        reader=csv.DictReader(stream)
        if any(c.startswith(('V_','V25_','V26_')) for c in reader.fieldnames):raise ValueError('R-only descriptor table required')
        for row in reader:
            if row['nomer'] in ('1401','355'):
                key='S5' if row['nomer']=='1401' else 'S6'
                if key in found:raise ValueError('duplicate control descriptor')
                found[key]=dict(json.loads(row['opisanie']),razmer=1.)
    if set(found)!={'S5','S6'}:raise ValueError('fixed controls missing')
    return found


def run(out,parent_go,synthetic_proof,*,loader=None,descriptors=None,accounting_root=None,control_callback=None):
    if parent_go!='C110_ROOT_GO':raise PermissionError('explicit C110_ROOT_GO required')
    root=Path(out)
    if root.exists():raise FileExistsError(root)
    from c110_independent_provenance import proof_guard,provenance
    proof=proof_guard(synthetic_proof)
    root.mkdir(parents=True,exist_ok=False)
    with (root/'synthetic_proof.json').open('xb') as stream:
        import os
        stream.write(Path(synthetic_proof).read_bytes());stream.flush();os.fsync(stream.fileno())
    durable_json(root/'authorization.json',dict(parent_go=parent_go,proof_sha256=file_sha(synthetic_proof),environment=proof['environment']))
    durable_json(root/'bootstrap_START.json',dict(status='START',stage='bounded_inputs',proof_sha256=file_sha(synthetic_proof)))
    try:
        return selected(root,loader,descriptors,accounting_root,control_callback,synthetic_proof,provenance,proof_guard)
    except BaseException as error:
        durable_json(root/'bootstrap_ERROR.json',dict(status='INTERRUPTED' if isinstance(error,(KeyboardInterrupt,SystemExit)) else 'ERROR',exception=type(error).__name__,message=str(error)))
        raise


def selected(root,loader,descriptors,accounting_root,control_callback,proof_path,provenance,guard):
    from c110_independent_book import SourceCache,central_result,control_result
    from c110_independent_stage import run_stage
    from c107_independent_run import _archive
    from c110_registry import append_start
    import pandas as pd
    if loader is None:
        from c105_inputs import load_markets
        loader=load_markets
    full,std,original,sources=loader()
    for raw in full['bary'].values():
        if not pd.to_datetime(raw.vremya).between('2014-01-01','2021-12-30 23:59:59').all():raise ValueError('only bounded R2014–2021 allowed')
    guard(proof_path);ops=operations() if descriptors is None else descriptors
    before=provenance(full,std,original,sources,ops);cache=SourceCache();callbacks={}
    from c110_independent_stage import NAMES
    for strategy in ('S5','S6'):
        callbacks['control_'+strategy]=lambda s=strategy:control_result(full,std,original,ops[s]) if control_callback is None else control_callback(s)
    for name in NAMES:callbacks[name]=lambda n=name:central_result(full,n,cache,years=range(2015,2022))
    target=ROOT/'docs/plany/diap/cel' if accounting_root is None else Path(accounting_root)
    hook=lambda n,s,start:append_start(target/f'prosmotry_c110_778407cf6_independent_{s}.csv',n,start)
    def finish_check():
        guard(proof_path)
        if canonical(provenance(full,std,original,sources,ops))!=canonical(before):raise ValueError('inputs/code changed during own RUN')
    def bounded(callback):
        def guarded():
            finish_check();value=callback();finish_check();return value
        return guarded
    callbacks={name:bounded(callback) for name,callback in callbacks.items()}
    result=run_stage(root/'selected',callbacks,before,archive=lambda store:_archive(store,guard(proof_path),sources),on_start=hook,finish_check=finish_check)
    durable_json(root/'bootstrap_SUCCESS.json',dict(status='SUCCESS',actual_callbacks=8))
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='command',required=True)
    run_parser=commands.add_parser('run')
    for option in ('out','parent-go','synthetic-proof'):run_parser.add_argument('--'+option,required=True)
    commands.add_parser('verify').add_argument('--out',required=True)
    args=parser.parse_args(argv)
    if args.command=='run':result=run(args.out,args.parent_go,args.synthetic_proof)
    else:
        from c110_independent_saved import verify
        result=verify(args.out)
    print(canonical(result))


if __name__=='__main__':main()

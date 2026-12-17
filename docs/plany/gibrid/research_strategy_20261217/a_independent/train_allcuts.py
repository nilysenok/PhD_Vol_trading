"""Bounded three-worker independent TRAIN expansion. No source before root GO."""
import argparse
from datetime import date
from hashlib import sha256
import json
import math
import multiprocessing as mp
from pathlib import Path
import subprocess
import time
from . import train_firstcut as base


def store(path,value):
    with Path(path).open('x') as stream:json.dump(base.encode(value),stream,indent=2,allow_nan=False)


def artifact(path,expected):
    body=Path(path).read_bytes()
    if sha256(body).hexdigest()!=expected:raise ValueError('independent all13 artifact changed')
    return json.loads(body)


def scopes():
    result={}
    for tag,year in (('full',2016),('T2019',2018)):
        for y in range(2015,year):
            for q in (1,2,3,4):result[tag,f'{y}Q{q}']=(date(y,3*q-2,1)-date(1970,1,1)).days
        result[tag,str(year)]=(date(year,1,1)-date(1970,1,1)).days
    return result


def worker(prefix,config,out):
    out=Path(out)
    try:
        from .train_solver import fit
        from .train_polish import polish
        for _,ids,logs in prefix.batches:ids.setflags(write=False);logs.setflags(write=False)
        for value in (prefix.counts,prefix.location,prefix.pi,prefix.key_counts,prefix.denominator,prefix.active):value.setflags(write=False)
        def branch(label,value):store(out/('BRANCH_'+label+'.json'),value)
        started=time.monotonic()
        old=fit(prefix.batches,prefix.location,prefix.batches[0][0],prefix.cut,config['tau'],config['options'],emit=branch)
        store(out/'OLD_CENTERED_TRAIN.json',old)
        if not old['passed']:
            store(out/'TRAIN_RESULT.json',dict(result=old,cut=prefix.cut,status='OLD_CENTERED_FAILED'))
            store(out/'DONE.json',dict(passed=False,status=old['status']));return
        def polished(label,value):store(out/('POLISH_'+label+'.json'),value)
        result=polish(old,prefix.location,prefix.batches,config['tau'],dict(config['options'],gtol=1e-9),emit=polished)
        store(out/'TRAIN_RESULT.json',dict(result=result,cut=prefix.cut,past_digest=prefix.past_digest,
              location=prefix.location,pi=prefix.pi,counts=prefix.counts,elapsed_seconds=time.monotonic()-started,
              primary_theta_input=False,protocol='NUMERICAL_POLISH1',quality=False,final=False))
        store(out/'DONE.json',dict(passed=bool(result['passed']),status=result['status']))
    except BaseException as error:
        store(out/'STOP.json',dict(status='FIRST_WORKER_FAILURE',reason=str(error),kind=type(error).__name__))


def run(args):
    if args.root_authorized is not True:raise PermissionError('independent all13 source GO absent')
    if (type(args.workers) is not int or not 1<=args.workers<=3
            or not math.isfinite(args.per_cut_seconds) or args.per_cut_seconds<=0):raise ValueError('independent bounded resources')
    config,binding=base.preflight(True)
    polish_path=base.REPO/'docs/plany/gibrid/prospective_842/CONFIG842_POLISH1.json'
    paths=[Path(__file__).parent/name for name in ('train_allcuts.py','train_expand_source.py','train_polish.py')]
    for path in [*paths,polish_path]:
        if subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(base.REPO))],cwd=base.REPO)!=path.read_bytes():
            raise ValueError('committed all13 caller/source/config required')
        binding[str(path.relative_to(base.REPO))]=sha256(path.read_bytes()).hexdigest()
    polish_config=json.loads(polish_path.read_text())
    if polish_config['tau']!=config['tau'] or polish_config['options']!={**config['options'],'gtol':1e-9}:
        raise ValueError('same numerical POLISH1 configuration required')
    receipt=artifact(args.primary_receipt,args.primary_receipt_sha256)
    first=artifact(args.first_result,args.first_result_sha256);parity=artifact(args.first_parity,args.first_parity_sha256)
    if not parity['passed'] or args.first_result_sha256 not in parity['input_sha256'].values():raise ValueError('first-cut forecast parity pending')
    if not first['result']['passed'] or not receipt['completed'] or receipt['unique_prefixes']!=13 or receipt['delivery_keys']!=54:
        raise ValueError('complete primary13/first independent TRAIN required')
    old_intent=json.loads((Path(args.first_result).parent/'RUN_INTENT.json').read_text())
    polish_key=str(polish_path.relative_to(base.REPO));old_polish_sha=old_intent['files'][polish_key]
    if sha256(polish_path.read_bytes()).hexdigest()!=old_polish_sha:
        scoped=dict(polish_config);scoped['all_cuts_allowed']=False
        if sha256((json.dumps(scoped,sort_keys=True,indent=2)+'\n').encode()).hexdigest()!=old_polish_sha:
            raise ValueError('only all_cuts_allowed may change in reused first configuration')
    for path,expected in old_intent['files'].items():
        if path==polish_key:continue
        if sha256((base.REPO/path).read_bytes()).hexdigest()!=expected:raise ValueError('first-cut procedure changed')
    expected=scopes();records={};cuts={};links=[];primary_root=Path(args.primary_receipt).parent
    for row in receipt['scopes']:
        scope=(row['tag'],row['block']);cut=expected.pop(scope);key=row['prefix_key']
        if key not in records:
            path=(primary_root/row['fit']['path']).resolve()
            if not path.is_relative_to(primary_root.resolve()):raise ValueError('primary fit path outside receipt')
            record=artifact(path,row['fit']['sha256'])
            if record['prefix_key']!=key or record['prefix']['cut']!=cut:raise ValueError('primary prefix link')
            records[key]=record;cuts[key]=cut
        elif cuts[key]!=cut:raise ValueError('same prefix key different cut')
        links.append(dict(tag=scope[0],block=scope[1],prefix_key=key))
    if expected or len(records)!=13 or len(set(cuts.values()))!=13:raise ValueError('exact13-prefix/18-scope schedule')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    store(out/'RUN_INTENT.json',dict(scope='INDEPENDENT_ALL13_TRAIN_ONLY',source_start='2014-06-09',source_stop_exclusive='2018-01-01',
          workers=args.workers,per_cut_seconds=args.per_cut_seconds,primary_receipt_sha256=args.primary_receipt_sha256,
          reused_first_result_sha256=args.first_result_sha256,first_parity_sha256=args.first_parity_sha256,files=binding))
    from .train_expand_source import load
    from .train_source import prepare
    import numpy as np
    frame=load(True);jobs=[];complete={}
    for key in sorted(records,key=lambda item:cuts[item]):
        prefix=prepare(frame,np.datetime64(cuts[key],'D'))
        if prefix.status!='READY' or prefix.past_digest!=records[key]['prefix']['past_digest']:raise ValueError('independent qualified past mismatch')
        directory=out/key;directory.mkdir()
        store(directory/'INPUT.json',dict(cut=prefix.cut,past_digest=prefix.past_digest,location=prefix.location,
              counts=prefix.counts,pi=prefix.pi,key_counts=prefix.key_counts,denominator=prefix.denominator))
        if prefix.cut==first['cut']:
            if prefix.past_digest!=first['past_digest']:raise ValueError('first-cut cache past mismatch')
            np.testing.assert_array_equal(prefix.location,first['location']);np.testing.assert_array_equal(prefix.pi,first['pi'])
            store(directory/'REUSE.json',dict(source=args.first_result,sha256=args.first_result_sha256,optimizer_rerun=False))
            complete[key]=dict(path=args.first_result,sha256=args.first_result_sha256,reused=True)
        else:jobs.append((key,prefix,records[key],directory))
    context=mp.get_context('spawn')
    for offset in range(0,len(jobs),args.workers):
        batch=jobs[offset:offset+args.workers];active=[];failed=False
        for key,prefix,record,directory in batch:
            store(directory/'RUN_INTENT.json',dict(cut=prefix.cut,prefix_key=key,independent_training=True))
            process=context.Process(target=worker,args=(prefix,config,str(directory)));started=time.monotonic();process.start()
            active.append((key,directory,process,started))
        while any(process.is_alive() for _,_,process,_ in active):
            for key,directory,process,started in active:
                process.join(timeout=.1)
                if process.is_alive() and time.monotonic()-started>args.per_cut_seconds:
                    process.terminate();process.join();store(directory/'RESOURCE_STOP.json',dict(status='PER_CUT_WALL_CAP'));failed=True
        for key,directory,process,_ in active:
            done=directory/'DONE.json'
            passed=process.exitcode==0 and done.exists() and json.loads(done.read_text())['passed']
            if passed:
                path=directory/'TRAIN_RESULT.json';complete[key]=dict(path=str(path),sha256=sha256(path.read_bytes()).hexdigest(),reused=False)
            else:failed=True
            print('INDEPENDENT_PREFIX',key[:12],'PASS' if passed else 'STOP',flush=True)
        if failed:
            store(out/'STOP.json',dict(status='FIRST_FAILED_BATCH_NO_FURTHER_DISPATCH',completed=complete,quality=False));return 1
    if len(complete)!=13:raise ValueError('incomplete independent13')
    deliveries=sorted(f"{row['tag']}_{row['block']}_{h}" for row in links for h in (1,5,22))
    store(out/'TRAIN_RECEIPT.json',dict(completed=True,passed=False,scope='TRAIN_COMPLETE_FORECAST_VALIDATION_PENDING',
          independent_training_performed=True,fit_receipt_sha256=args.primary_receipt_sha256,forecast_receipt_sha256=None,
          prefix_keys=sorted(complete),delivery_keys=deliveries,prefixes=complete,scopes=links,
          reused_first_cut=True,new_model_prefixes=12,full_prediction_comparison_passed=False,quality_admission=False))
    return 0


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root-authorized',action='store_true');parser.add_argument('--out')
    parser.add_argument('--workers',type=int,default=3);parser.add_argument('--per-cut-seconds',type=float)
    for name in ('primary-receipt','primary-receipt-sha256','first-result','first-result-sha256','first-parity','first-parity-sha256'):
        parser.add_argument('--'+name)
    args=parser.parse_args()
    if not args.root_authorized:print('DEFAULT DENY: all13 TRAIN preparation only')
    elif any(getattr(args,name) is None for name in ('out','per_cut_seconds','primary_receipt','primary_receipt_sha256','first_result','first_result_sha256','first_parity','first_parity_sha256')):
        parser.error('explicit bound artifacts/out/per-cut-seconds required')
    else:
        try:raise SystemExit(run(args))
        except Exception as error:
            out=Path(args.out)
            if not isinstance(error,FileExistsError) and (out/'RUN_INTENT.json').exists() and not (out/'STOP.json').exists():
                store(out/'STOP.json',dict(status='FIRST_CALLER_FAILURE',reason=str(error),kind=type(error).__name__))
            raise

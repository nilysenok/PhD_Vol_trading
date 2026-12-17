"""One qualified load, thirteen own endpoint refinements, at most three workers."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import multiprocessing as mp
import subprocess
import time
from . import train_firstcut as base
from .train_allcuts import artifact,store,scopes


def worker(prefix,old,config,out):
    out=Path(out)
    try:
        from .train_polish2 import polish
        for _,ids,logs in prefix.batches:ids.setflags(write=False);logs.setflags(write=False)
        for value in (prefix.location,prefix.pi):value.setflags(write=False)
        def emit(label,value):store(out/('BRANCH_'+label+'.json'),value)
        started=time.monotonic();result=polish(old,prefix.location,prefix.batches,config['tau'],config['options'],emit)
        store(out/'TRAIN_RESULT.json',dict(result=result,cut=prefix.cut,past_digest=prefix.past_digest,
              location=prefix.location,pi=prefix.pi,counts=prefix.counts,elapsed_seconds=time.monotonic()-started,
              protocol='NUMERICAL_POLISH2',optimization_gtol=1e-10,primary_theta_input=False,quality=False,final=False))
        store(out/'DONE.json',dict(passed=bool(result['passed']),status=result['status']))
    except BaseException as error:store(out/'STOP.json',dict(status='FIRST_POLISH2_WORKER_FAILURE',reason=str(error),kind=type(error).__name__))


def run(args):
    if args.root_authorized is not True:raise PermissionError('independent POLISH2 source GO absent')
    if type(args.workers) is not int or not 1<=args.workers<=3 or not math.isfinite(args.per_cut_seconds) or args.per_cut_seconds<=0:
        raise ValueError('POLISH2 bounded max3 resources')
    config,binding=base.preflight(True);config=dict(config,options=dict(config['options'],gtol=1e-10))
    for name in ('train_allcuts_polish2.py','train_polish2.py','train_expand_source.py'):
        path=Path(__file__).parent/name;relative=str(path.relative_to(base.REPO))
        if subprocess.check_output(['git','show','HEAD:'+relative],cwd=base.REPO)!=path.read_bytes():raise ValueError('committed POLISH2 runtime required')
        binding[relative]=sha256(path.read_bytes()).hexdigest()
    receipt=artifact(args.old_receipt,args.old_sha256)
    if (receipt['completed'] is not True or receipt['independent_training_performed'] is not True
            or len(receipt['prefixes'])!=13 or len(receipt['delivery_keys'])!=54):raise ValueError('completed own13 POLISH1 required')
    expected=scopes();cuts={}
    for row in receipt['scopes']:
        cut=expected.pop((row['tag'],row['block']));key=row['prefix_key']
        if key in cuts and cuts[key]!=cut:raise ValueError('old key/cut alias')
        cuts[key]=cut
    if expected or set(cuts)!=set(receipt['prefixes']) or len(set(cuts.values()))!=13:raise ValueError('exact13/18 schedule')
    records={}
    for key,row in receipt['prefixes'].items():
        path=Path(row['path']);path=path if path.is_absolute() else base.REPO/path
        record=artifact(path,row['sha256'])
        if record['cut']!=cuts[key] or record['result']['passed'] is not True:raise ValueError('own saved completed cut required')
        records[key]=record
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    store(out/'RUN_INTENT.json',dict(scope='INDEPENDENT_ALL13_NUMERICAL_POLISH2',old_train_receipt_sha256=args.old_sha256,
          files=binding,tau=1.,options=config['options'],source_window='2014-06-09..<2018-01-01',
          workers=args.workers,per_cut_seconds=args.per_cut_seconds,optimizer_restart=False,quality=False))
    from .train_expand_source import load
    from .train_source import prepare
    import numpy as np
    frame=load(True);jobs=[];complete={}
    for key in sorted(cuts,key=cuts.get):
        prefix=prepare(frame,np.datetime64(cuts[key],'D'));old=records[key]
        if prefix.status!='READY' or prefix.past_digest!=old['past_digest']:raise ValueError('same qualified own prefix required')
        np.testing.assert_array_equal(prefix.location,old['location']);np.testing.assert_array_equal(prefix.pi,old['pi'])
        directory=out/key;directory.mkdir();store(directory/'RUN_INTENT.json',dict(cut=prefix.cut,old_result_sha256=receipt['prefixes'][key]['sha256']))
        jobs.append((key,prefix,old['result'],directory))
    context=mp.get_context('spawn')
    for offset in range(0,len(jobs),args.workers):
        active=[];failed=False
        for key,prefix,old,directory in jobs[offset:offset+args.workers]:
            process=context.Process(target=worker,args=(prefix,old,config,str(directory)));started=time.monotonic();process.start()
            active.append((key,directory,process,started))
        while any(process.is_alive() for _,_,process,_ in active):
            for key,directory,process,started in active:
                process.join(timeout=.1)
                if process.is_alive() and time.monotonic()-started>args.per_cut_seconds:
                    process.terminate();process.join();store(directory/'RESOURCE_STOP.json',dict(status='PER_CUT_WALL_CAP'));failed=True
        for key,directory,process,_ in active:
            done=directory/'DONE.json';passed=process.exitcode==0 and done.exists() and json.loads(done.read_text())['passed']
            if passed:
                path=directory/'TRAIN_RESULT.json';complete[key]=dict(path=str(path),sha256=sha256(path.read_bytes()).hexdigest(),reused=False)
            else:failed=True
            print('INDEPENDENT_POLISH2',key[:12],'PASS' if passed else 'STOP',flush=True)
        if failed:store(out/'STOP.json',dict(status='FIRST_FAILED_POLISH2_BATCH',completed=complete));return 1
    store(out/'TRAIN_RECEIPT.json',dict(completed=True,passed=False,scope='POLISH2_TRAIN_COMPLETE_FORECAST_PENDING',
          independent_training_performed=True,fit_receipt_sha256=receipt['fit_receipt_sha256'],forecast_receipt_sha256=None,
          old_train_receipt_sha256=args.old_sha256,prefix_keys=sorted(complete),delivery_keys=receipt['delivery_keys'],
          prefixes=complete,scopes=receipt['scopes'],protocol='NUMERICAL_POLISH2',optimization_gtol=1e-10,
          full_prediction_comparison_passed=False,quality_admission=False))
    return 0


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root-authorized',action='store_true');p.add_argument('--workers',type=int,default=3)
    p.add_argument('--per-cut-seconds',type=float)
    for field in ('old-receipt','old-sha256','out'):p.add_argument('--'+field)
    a=p.parse_args()
    if not a.root_authorized:print('DEFAULT DENY: own POLISH2 preparation only')
    elif any(getattr(a,k) is None for k in ('old_receipt','old_sha256','out','per_cut_seconds')):p.error('explicit immutable receipt/fresh out/resource cap required')
    else:
        try:raise SystemExit(run(a))
        except Exception as error:
            output=Path(a.out)
            if not isinstance(error,FileExistsError) and (output/'RUN_INTENT.json').exists() and not (output/'STOP.json').exists():
                store(output/'STOP.json',dict(status='FIRST_POLISH2_CALLER_FAILURE',reason=str(error),kind=type(error).__name__))
            raise

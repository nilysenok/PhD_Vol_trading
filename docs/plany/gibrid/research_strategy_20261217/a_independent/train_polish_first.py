"""First-cut-only independent POLISH1; old outputs remain immutable."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from . import train_firstcut as base

CONFIG=base.REPO/'docs/plany/gibrid/prospective_842/CONFIG842_POLISH1.json'


def store(path,value):
    with Path(path).open('x') as stream:json.dump(base.encode(value),stream,indent=2,allow_nan=False)


def read(path,expected):
    body=Path(path).read_bytes()
    if sha256(body).hexdigest()!=expected:raise ValueError('POLISH1 immutable input changed')
    return json.loads(body)


def run(args):
    if args.root_authorized is not True:raise PermissionError('independent POLISH1 GO absent')
    original,binding=base.preflight(True);config=json.loads(CONFIG.read_text())
    for path in (Path(__file__).resolve(),Path(__file__).parent/'train_polish.py',CONFIG):
        if subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(base.REPO))],cwd=base.REPO)!=path.read_bytes():
            raise ValueError('committed independent POLISH1 code/config required')
        binding[str(path.relative_to(base.REPO))]=sha256(path.read_bytes()).hexdigest()
    if config['tau']!=original['tau'] or config['options']!={**original['options'],'gtol':1e-9}:
        raise ValueError('POLISH1 changes beyond numerical target')
    old=read(args.old_result,args.old_sha256);primary=read(args.primary,args.primary_sha256)
    if old['cut']!=16436 or primary['prefix']['cut']!=16436:raise ValueError('firstcut-only POLISH1 scope')
    old_files=json.loads((Path(args.old_result).parent/'RUN_INTENT.json').read_text())['files']
    for path,digest in old_files.items():
        if sha256((base.REPO/path).read_bytes()).hexdigest()!=digest:raise ValueError('old TRAIN procedure changed')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    store(out/'RUN_INTENT.json',dict(scope='INDEPENDENT_FIRSTCUT_NUMERICAL_POLISH1',source_start='2014-06-09',cut='2015-01-01',
          old_result_sha256=args.old_sha256,primary_polish_sha256=args.primary_sha256,files=binding,prior_restart=False))
    try:
        from .train_source import prepare
        from .train_polish import polish
        from .train_predict import law,refilter,forecast
        import numpy as np
        prefix=prepare(base.load_past(True),'2015-01-01')
        if prefix.status!='READY' or prefix.past_digest!=old['past_digest'] or prefix.past_digest!=primary['prefix']['past_digest']:
            raise ValueError('same immutable firstcut past required')
        np.testing.assert_array_equal(prefix.location,old['location']);np.testing.assert_array_equal(prefix.pi,old['pi'])
        filter_diagnostic={}
        for i,label in enumerate(('diagonal','full')):
            point=primary['result'][label];model=law(np.array(point['theta']),prefix.location)
            mean,p,last=refilter(model,prefix.batches)
            if point['terminal_day']!=last or last!=prefix.cut-1:raise ValueError('primary terminal state clock')
            dm=float(np.max(abs(mean-np.asarray(point['terminal_mean']))));dp=float(np.max(abs(p-np.asarray(point['terminal_covariance']))))
            filter_diagnostic[label]=dict(mean_max_abs=dm,covariance_max_abs=dp,passed=dm<=1e-11 and dp<=1e-11)
        store(out/'SAME_PRIMARY_THETA_FILTER.json',filter_diagnostic)
        if not all(x['passed'] for x in filter_diagnostic.values()):raise ValueError('same-theta filter parity failed')
        def branch(label,value):
            print('INDEPENDENT_POLISH1',label,value['status'],value.get('free_gradient_inf'),flush=True)
            store(out/('BRANCH_'+label+'.json'),value)
        result=polish(old['result'],prefix.location,prefix.batches,config['tau'],config['options'],emit=branch)
        payload=dict(status='TRAIN_COMPLETE' if result['passed'] else 'POLISH1_NUMERICAL_STOP',result=result,
                     past_digest=prefix.past_digest,counts=prefix.counts,location=prefix.location,pi=prefix.pi,
                     cut=prefix.cut,old_result_sha256=args.old_sha256,primary_polish_sha256=args.primary_sha256,
                     protocol='NUMERICAL_POLISH1',comparison_passed=False,quality=False,final=False)
        if result['passed']:
            predictions={};primary_predictions={}
            for label,point in (('D',result['diagonal']),('J',result[result['selected'].lower()])):
                model=law(point['theta'],prefix.location);mean,p,last=refilter(model,prefix.batches)
                predictions[label]=forecast(model,mean,p,last,prefix.cut,prefix.pi,10000,1e-13,1e-13)
            for label,point in (('D',primary['result']['diagonal']),('J',primary['result'][primary['result']['selected'].lower()])):
                model=law(np.array(point['theta']),prefix.location)
                primary_predictions[label]=forecast(model,np.array(point['terminal_mean']),np.array(point['terminal_covariance']),
                        int(point['terminal_day']),prefix.cut,prefix.pi,10000,1e-13,1e-13)
            payload.update(cut_origin_predictions=predictions,primary_fixed_theta_predictions=primary_predictions)
        store(out/'TRAIN_RESULT.json',payload);return 0 if result['passed'] else 1
    except BaseException as error:
        store(out/'STOP.json',dict(status='FIRST_POLISH1_STOP',reason=str(error),kind=type(error).__name__));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root-authorized',action='store_true')
    for field in ('out','old-result','old-sha256','primary','primary-sha256'):parser.add_argument('--'+field)
    args=parser.parse_args()
    if not args.root_authorized:print('DEFAULT DENY: independent firstcut POLISH1 preparation')
    elif any(getattr(args,name) is None for name in ('out','old_result','old_sha256','primary','primary_sha256')):parser.error('explicit immutable artifacts/out required')
    else:raise SystemExit(run(args))

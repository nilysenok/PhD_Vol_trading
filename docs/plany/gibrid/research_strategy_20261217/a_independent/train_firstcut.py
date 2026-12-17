"""Bounded independent first-cut TRAIN. Default deny; root GO still required."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

REPO=Path(__file__).resolve().parents[5]
CONFIG=REPO/'docs/plany/gibrid/prospective_842/CONFIG842_CENTERED1.json'
MODULES=('reference.py','solver_reference.py','gradient_reference.py','train_ad.py','train_filter.py',
         'train_source.py','train_solver.py','train_refine.py','train_delta.py','train_predict.py',
         'train_complex.py','train_audit.py','train_firstcut.py')


def preflight(root_authorized=False):
    if root_authorized is not True:raise PermissionError('independent TRAIN source GO absent')
    here=Path(__file__).parent
    files=[here/name for name in MODULES]+[CONFIG]
    config=json.loads(CONFIG.read_text());files.append(REPO/config['card_path'])
    for path in files:
        if subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(REPO))],cwd=REPO)!=path.read_bytes():
            raise ValueError('independent TRAIN committed code/config/card required')
    if sha256((REPO/config['card_path']).read_bytes()).hexdigest()!=config['card_sha256']:
        raise ValueError('independent TRAIN card changed')
    for path,expected in config['runtime_sha256'].items():
        if sha256((REPO/path).read_bytes()).hexdigest()!=expected:raise ValueError('qualified runtime/source contract changed')
    options=dict(gtol=1e-7,maxiter=2000,xrtol=0.,c1=1e-4,c2=.9,certificate_atol=2e-9,certificate_rtol=2e-9)
    if type(config['tau']) is not float or config['tau']!=1. or config['options']!=options:
        raise ValueError('independent TRAIN fixed numerical options')
    if config['numerical_amendment']!='ORIGINAL_BFGS_THEN_ONE_SCIPY2_CENTERED_REFINEMENT_TOTAL_MAXITER2000':
        raise ValueError('independent TRAIN numerical amendment')
    return config,{str(path.relative_to(REPO)):sha256(path.read_bytes()).hexdigest() for path in files}


def load_past(root_authorized=False):
    if root_authorized is not True:raise PermissionError('independent TRAIN raw GO absent')
    from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.readers import HERE,opaque
    contract=json.loads((HERE/'SOURCE_CONTRACT.json').read_text())
    lock=REPO/contract['qualified_reader_lock_path']
    if opaque(lock)!=contract['qualified_reader_lock_sha256']:raise ValueError('qualified source code lock changed')
    for path,value in json.loads(lock.read_text())['files'].items():
        if opaque(REPO/path)!=value:raise ValueError('qualified source code closure changed')
    for path,value in contract['code_chain_sha256'].items():
        if opaque(REPO/path)!=value:raise ValueError('qualified source resolver code changed')
    if opaque(REPO/contract['source_metadata'])!=contract['source_metadata_sha256']:raise ValueError('qualified source metadata changed')
    raw=Path(contract['source_path'])
    if opaque(raw)!=contract['source_file_sha256']:raise ValueError('qualified whole95321 version changed')
    from models_v2.gl3v.gibrid.krug39_41_core import PRICE
    if PRICE.resolve()!=raw.resolve():raise ValueError('qualified source resolver path changed')
    import pandas as pd
    frame=pd.read_parquet(raw,columns=['date','ticker','rv'],
                          filters=[('date','>=',pd.Timestamp('2014-06-09')),('date','<',pd.Timestamp('2015-01-01'))])
    if opaque(raw)!=contract['source_file_sha256']:raise ValueError('qualified source changed during read')
    if not ((frame.date>=pd.Timestamp('2014-06-09'))&(frame.date<pd.Timestamp('2015-01-01'))).all():
        raise ValueError('independent TRAIN strict projection clock')
    return frame


def encode(value):
    if hasattr(value,'tolist'):return encode(value.tolist())
    if isinstance(value,dict):return {key:encode(x) for key,x in value.items()}
    if isinstance(value,(list,tuple)):return [encode(x) for x in value]
    return value


def run(out,root_authorized=False,primary_path=None,primary_sha256=None):
    config,binding=preflight(root_authorized);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    intent=dict(scope='INDEPENDENT_DYN842_FIRSTCUT_TRAIN_ONLY',source_start='2014-06-09',cut='2015-01-01',
                model_initialization='OWN_PRIOR_MODE_AND_OWN_PAST_SPECTRAL',primary_theta_input=False,files=binding)
    (out/'RUN_INTENT.json').write_text(json.dumps(intent,indent=2)+'\n')
    try:
        from .train_source import prepare,START
        from .train_solver import fit
        from .train_predict import law,refilter,forecast
        from .train_audit import endpoints
        prefix=prepare(load_past(root_authorized),'2015-01-01')
        if prefix.status!='READY':raise ValueError('independent TRAIN source not ready:'+prefix.status)
        inputs=dict(past_digest=prefix.past_digest,counts=prefix.counts,location=prefix.location,pi=prefix.pi,
                    key_counts=prefix.key_counts,denominator=prefix.denominator,cut=prefix.cut,source_start=START)
        with (out/'TRAIN_INPUT.json').open('x') as stream:json.dump(encode(inputs),stream,indent=2,allow_nan=False)
        if primary_path is None or primary_sha256 is None:raise ValueError('explicit root-selected primary audit artifact required')
        body=Path(primary_path).read_bytes()
        if sha256(body).hexdigest()!=primary_sha256:raise ValueError('primary endpoint artifact changed')
        audit=endpoints(json.loads(body),prefix,config['tau'],config['options']['gtol'])
        with (out/'PRIMARY_ENDPOINT_AUDIT.json').open('x') as stream:json.dump(encode(audit),stream,indent=2,allow_nan=False)
        def branch(label,value):
            print('INDEPENDENT',label,value['status'],value.get('free_gradient_inf'),flush=True)
            with (out/('BRANCH_'+label+'.json')).open('x') as stream:json.dump(encode(value),stream,indent=2,allow_nan=False)
        result=fit(prefix.batches,prefix.location,START,prefix.cut,config['tau'],config['options'],emit=branch)
        payload=dict(status='TRAIN_COMPLETE' if result['passed'] else 'TRAIN_NUMERICAL_STOP',result=result,
                     past_digest=prefix.past_digest,counts=prefix.counts,location=prefix.location,pi=prefix.pi,
                     key_counts=prefix.key_counts,denominator=prefix.denominator,cut=prefix.cut,
                     source_start=START,primary_theta_input=False,comparison_passed=False,quality=False,final=False)
        if result['passed']:
            predictions={}
            for label,theta in [('D',result['diagonal']['theta']),('J',result['selected_theta'])]:
                model=law(theta,prefix.location);mean,p,last=refilter(model,prefix.batches)
                predictions[label]=forecast(model,mean,p,last,prefix.cut,prefix.pi,10000,1e-13,1e-13)
            payload['cut_origin_predictions']=predictions
        with (out/'TRAIN_RESULT.json').open('x') as stream:json.dump(encode(payload),stream,indent=2,allow_nan=False)
        return 0 if result['passed'] else 1
    except BaseException as error:
        with (out/'STOP.json').open('x') as stream:json.dump(dict(status='FIRST_STOP',reason=str(error),kind=type(error).__name__),stream,indent=2)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root-authorized',action='store_true');parser.add_argument('--out')
    parser.add_argument('--primary');parser.add_argument('--primary-sha256')
    args=parser.parse_args()
    if not args.root_authorized:print('DEFAULT DENY: independent TRAIN preparation only; no source read')
    elif not args.out:parser.error('explicit fresh --out required')
    elif not args.primary or not args.primary_sha256:parser.error('explicit --primary/--primary-sha256 required')
    else:raise SystemExit(run(args.out,True,args.primary,args.primary_sha256))

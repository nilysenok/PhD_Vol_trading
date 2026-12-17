"""One root-owned DYN842 raw DEV fit attempt; default deny, no quality/issue IO."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys

REPO=Path(__file__).resolve().parents[4]
CONFIG=REPO/'docs/plany/gibrid/prospective_842/CONFIG842.json'


def digest(path):return sha256(Path(path).read_bytes()).hexdigest()


def encode(value):
    if hasattr(value,'tolist'):return encode(value.tolist())
    if isinstance(value,dict) or hasattr(value,'items'):return {str(k):encode(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [encode(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):return {'nonfinite':value.hex()}
    return value


def store(path,value):
    with Path(path).open('x') as stream:
        json.dump(encode(value),stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())


def preflight():
    config=json.loads(CONFIG.read_text())
    for path in (Path(__file__).resolve(),CONFIG,REPO/config['card_path']):
        if subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(REPO))],cwd=REPO)!=path.read_bytes():
            raise ValueError('842_COMMITTED_CODE_CONFIG_CARD_REQUIRED')
    if digest(REPO/config['card_path'])!=config['card_sha256']:raise ValueError('842_FIXED_CARD_CHANGED')
    for relative,expected in config['runtime_sha256'].items():
        if digest(REPO/relative)!=expected:raise ValueError('842_RUNTIME_CHANGED:'+relative)
    if config['scope']!='DYN842_RAW_DEV_FIT_ONLY' or config['source_endpoints']!={'full':'2016-12-31','T2019':'2018-12-31'}:
        raise ValueError('842_FIXED_DEV_SCOPE')
    expected_options=dict(gtol=1e-7,maxiter=2000,xrtol=0.0,c1=1e-4,c2=.9,certificate_atol=2e-9,certificate_rtol=2e-9)
    if type(config['tau']) is not float or config['tau']!=1.0 or config['options']!=expected_options:
        raise ValueError('842_FIXED_TAU_OPTIONS_CHANGED')
    runtime=dict(config['runtime_sha256']);runtime[str(Path(__file__).resolve().relative_to(REPO))]=digest(__file__)
    code=sha256(json.dumps(runtime,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return config,digest(CONFIG),code


def execute(config,out,config_digest,code_digest,load_source,load_native,solver):
    """Injectable fake caller; actual entry supplies only the qualified adapters."""
    from .adapter842.keys import schedule
    from .adapter842.plan import prepare
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    store(out/'RUN_INTENT.json',dict(scope=config['scope'],config_sha256=config_digest,code_digest=code_digest,
        card_sha256=config['card_sha256'],source_endpoints=config['source_endpoints'],
        fit_only=True,forecast_reads=False,Y_v_LJ_reads=False,quality=False,final=False))
    completed={};scope_rows=[]
    try:
        sources={tag:load_source(end) for tag,end in config['source_endpoints'].items()}
        natives={key:load_native(key) for key in sorted(schedule())}
        plan=prepare(sources,natives,config_digest,code_digest)
        summaries={key:dict(cut=p.cut,start=p.start,status=p.status,past_digest=p.past_digest,
            counts=p.counts,active=p.active,location=p.location,pi=p.pi,key_counts=p.key_counts,
            civil_counts=p.civil_counts,all17_Ni22=p.all17_Ni22) for key,p in plan.prefixes.items()}
        store(out/'POTENTIAL54.json',dict(scopes=plan.scopes,deliveries=plan.deliveries,gates=plan.gates,
            prefixes=summaries,passed=plan.passed,source_domain_failure=plan.source_domain_failure))
        print('POTENTIAL',len(plan.deliveries),len(plan.scopes),len(plan.prefixes),'gates',sum(g['passed'] for g in plan.gates),flush=True)
        if plan.source_domain_failure or not plan.passed:raise ValueError('842_GLOBAL_SOURCE_POTENTIAL_FAILED_BEFORE_FIT')
        (out/'fits').mkdir();(out/'scopes').mkdir()
        ordered=sorted(plan.scopes,key=lambda row:(plan.prefixes[row['prefix_key']].cut,row['tag'],row['block']))
        for number,scope in enumerate(ordered,1):
            key=scope['prefix_key'];prefix=plan.prefixes[key];reused=key in completed
            if not reused:
                print('FIT',number,'/18',prefix.cut,key[:12],flush=True)
                result=(dict(status='COLD_NO_FIT',passed=False,fitted=False) if prefix.status=='COLD_NO_FIT'
                    else solver(prefix.prepared,prefix.start,prefix.cut,config['tau'],dict(config['options'])))
                fit=dict(prefix_key=key,prefix=summaries[key],result=result,config_sha256=config_digest,code_digest=code_digest,
                    source_endpoints=config['source_endpoints'],quality=False,source_model_admission=False)
                fit_path=out/'fits'/(key+'.json');store(fit_path,fit)
                completed[key]=dict(path=str(fit_path.relative_to(out)),sha256=digest(fit_path),status=result['status'])
                if prefix.status!='COLD_NO_FIT' and not result.get('passed',False):
                    raise ValueError('842_NUMERICAL_FIT_FAILED:'+result['status'])
            row=dict(scope,fit=completed[key],fit_reused=reused)
            store(out/'scopes'/(scope['tag']+'_'+scope['block']+'.json'),row);scope_rows.append(row)
            print('SCOPE',number,'/18',scope['tag'],scope['block'],'REUSE' if reused else 'NEW',flush=True)
        if len(scope_rows)!=18:raise ValueError('842_INCOMPLETE18_SCOPES')
        receipt=dict(scope=config['scope'],completed=True,scopes=scope_rows,unique_prefixes=len(completed),
            delivery_keys=54,config_sha256=config_digest,code_digest=code_digest,
            independent_ACTUALTRAIN_required=True,independent_ACTUALTRAIN_passed=False,
            forecasts_emitted=0,current_Y_reads=0,quality=False,final=False,source_model_admission=False)
        store(out/'FIT_RECEIPT.json',receipt);return 0
    except BaseException as error:
        store(out/'STOP.json',dict(status='STOP_FIRST_FAILURE',error_type=type(error).__name__,reason=str(error),
            completed_prefixes=completed,completed_scope_rows=scope_rows,no_restart=True,quality=False,final=False))
        print('STOP',type(error).__name__,str(error),flush=True);return 1


def run(root_source_read=False):
    if root_source_read is not True:raise PermissionError('842_ROOT_SOURCE_FIT_GO_REQUIRED')
    config,config_sha,code_sha=preflight()
    from .adapter842.readers import source,native_metadata
    from .adjoint_optimizer import solve
    return execute(config,REPO/config['output'],config_sha,code_sha,
        lambda end:source(end,root_read_allowed=True),lambda key:native_metadata(key,root_read_allowed=True),solve)


def fake_test():
    import tempfile
    import numpy as np
    from .adapter842.synthetic import fake,Packet
    from .adapter842.frame import SourceFrame
    from .adapter842.keys import schedule,native
    config=json.loads(CONFIG.read_text());frame=fake();calls=[]
    sources={tag:SourceFrame(frame[frame.date<=end],end) for tag,end in config['source_endpoints'].items()}
    metadata={key:native(Packet(np.arange(info['cut'],info['end']+np.timedelta64(1,'D'))[:30]),key)
              for key,info in schedule().items()}
    with tempfile.TemporaryDirectory() as temp:
        out=Path(temp)/'successful'
        def solver(prepared,start,cut,tau,options):
            assert (out/'POTENTIAL54.json').exists() and tau==1.0 and options['gtol']==1e-7
            calls.append(cut)
            return dict(status='CONVERGED',passed=True,selected='DIAGONAL',theta=np.zeros(222),synthetic_stub=True)
        assert execute(config,out,'c'*64,'d'*64,
            lambda end:sources[next(tag for tag,e in config['source_endpoints'].items() if e==end)],metadata.__getitem__,solver)==0
        receipt=json.loads((out/'FIT_RECEIPT.json').read_text())
        assert len(calls)==13 and len(receipt['scopes'])==18 and receipt['delivery_keys']==54
        try:execute(config,out,'c'*64,'d'*64,lambda end:None,lambda key:None,solver)
        except FileExistsError:pass
        else:raise AssertionError('prior output overwritten')
        failed=Path(temp)/'failed';count=[]
        def broken(*args):
            assert (failed/'POTENTIAL54.json').exists();count.append(1)
            return dict(status='MAXITER',passed=False)
        assert execute(config,failed,'c'*64,'d'*64,
            lambda end:sources[next(tag for tag,e in config['source_endpoints'].items() if e==end)],metadata.__getitem__,broken)==1
        assert len(count)==1 and (failed/'STOP.json').exists() and not (failed/'FIT_RECEIPT.json').exists()
    print('PASS FAKE: potential54 before any solver,13 cached fits/18 records,first numeric STOP,exclusive output; actual reads/fits0')


if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group();g.add_argument('--run',action='store_true');g.add_argument('--fake-test',action='store_true')
    p.add_argument('--root-source-read',action='store_true');a=p.parse_args()
    if a.fake_test:fake_test()
    elif not a.run:print('DEFAULT DENY: preparation only; root owns explicit --run --root-source-read after commit/GO')
    else:sys.exit(run(a.root_source_read))

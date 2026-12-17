"""Root-owned primary forecasts after completed FIT; TRAIN remains a final gate."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from .run842_fit import REPO,digest,store

CONFIG=REPO/'docs/plany/gibrid/prospective_842/CONFIG842_FORECAST.json'


def frozen(path):
    if subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(REPO))],cwd=REPO)!=path.read_bytes():
        raise ValueError('842_FORECAST_COMMITTED_INPUT_REQUIRED:'+path.name)


def preflight():
    config=json.loads(CONFIG.read_text());root=REPO/config['fit_root'];receipt_path=root/'FIT_RECEIPT.json'
    for path in (Path(__file__).resolve(),CONFIG,REPO/config['card_path'],receipt_path):frozen(path)
    if digest(REPO/config['card_path'])!=config['card_sha256']:raise ValueError('842_FORECAST_CARD_CHANGED')
    for relative,expected in config['runtime_sha256'].items():
        if digest(REPO/relative)!=expected:raise ValueError('842_FORECAST_RUNTIME_CHANGED:'+relative)
    if config['tail']!=dict(absolute_tolerance=1e-13,relative_tolerance=1e-13,max_days=10000):raise ValueError('842_FIXED_TAIL_RULE')
    receipt=json.loads(receipt_path.read_text())
    if not receipt['completed'] or len(receipt['scopes'])!=18 or receipt['delivery_keys']!=54:
        raise ValueError('842_COMPLETE_FIT18_REQUIRED')
    from .adapter842.keys import schedule
    expected={(v['tag'],v['block']) for v in schedule().values()}
    if {(r['tag'],r['block']) for r in receipt['scopes']}!=expected:raise ValueError('842_EXACT_FIT_SCOPES')
    fit_records={};definitions=schedule()
    for row in receipt['scopes']:
        if row['fit']['path']!='fits/'+row['prefix_key']+'.json':raise ValueError('842_FIT_PATH_SCOPE')
        path=root/row['fit']['path'];frozen(path)
        if digest(path)!=row['fit']['sha256']:raise ValueError('842_IMMUTABLE_FIT_ARTIFACT')
        fit=fit_records.setdefault(row['prefix_key'],json.loads(path.read_text()))
        if fit['prefix_key']!=row['prefix_key'] or fit['config_sha256']!=receipt['config_sha256'] or fit['code_digest']!=receipt['code_digest']:
            raise ValueError('842_FIT_VERSION_BINDING')
        expected_cut=int(definitions[f"{row['tag']}_{row['block']}_1"]['cut'].astype(int))
        if fit['prefix']['cut']!=expected_cut or fit['source_endpoints']!=config['source_endpoints']:
            raise ValueError('842_FIT_CUT_OR_SOURCE_BINDING')
        if fit['result']['status']=='COLD_NO_FIT':
            if fit['prefix']['status']!='COLD_NO_FIT':raise ValueError('842_COLD_FIT_STATUS')
        else:endpoint_certificate(fit['result'])
    return config,root,receipt,digest(receipt_path),fit_records


def endpoint_certificate(result):
    if result.get('passed') is not True or result.get('status')!='COMPLETED':raise ValueError('842_SUCCESSFUL_COMPLETE_FIT_REQUIRED')
    for name in ('diagonal','full'):
        point=result[name]
        if not np.isfinite(point['J']):raise ValueError('842_FINITE_ORIGINAL_J_REQUIRED')
        theta=np.asarray(point['theta'],float);gradient=np.asarray(point['gradient'],float)
        free=np.r_[np.arange(17),np.arange(35,222)] if name=='diagonal' else np.arange(222)
        if theta.shape!=(222,) or gradient.shape!=(222,) or not np.isfinite(theta).all() or not np.isfinite(gradient).all():
            raise ValueError('842_FINITE_ORIGINAL_ENDPOINT_REQUIRED')
        if abs(gradient[free]).max()>1e-7 or (name=='diagonal' and np.any(theta[17:35]!=0)):
            raise ValueError('842_ORIGINAL_GRADIENT_OR_DIAGONAL_DOMAIN')
        if not (point['passed'] and point['status']=='CONVERGED' and point['original_certificate_equal']
                and point['gradient_criterion_met'] and point['free_gradient_inf']<=1e-7):
            raise ValueError('842_ORIGINAL_ENDPOINT_CERTIFICATE_REQUIRED')
    expected='FULL' if result['full']['J']<result['diagonal']['J'] else 'DIAGONAL'
    if result['selected']!=expected:raise ValueError('842_FROZEN_PAST_J_SELECTION')
    chosen=result['full' if expected=='FULL' else 'diagonal']['theta']
    if not np.array_equal(chosen,result['selected_theta']):raise ValueError('842_SELECTED_THETA_CHANGED')


def cold_provider(tag,civil,natives):
    # Lazy cold-only own reference; never part of process FIT or active issue.
    from .adapter842.readers import HERE,opaque
    contract=json.loads((HERE/'SOURCE_CONTRACT.json').read_text());path=REPO/contract['lineage_path']
    if opaque(path)!=contract['lineage_sha256']:raise ValueError('842_COLD_LINEAGE')
    lineage=json.loads(path.read_text());path=REPO/'docs/plany/gibrid/civil_provider_dev/data/manifest.json'
    if opaque(path)!=lineage['metadata_sha256']['civil_provider_dev/data/manifest.json']:raise ValueError('842_COLD_PARENT_MANIFEST')
    from models_v2.gl3v.gibrid.a1_head_io840 import anchors
    dates,values,_=anchors(json.loads(path.read_text()),tag);at=dates.searchsorted(civil)
    if (at>=len(dates)).any() or not np.array_equal(dates[at],civil):raise ValueError('842_COLD_CIVIL_PROJECTION')
    value=values[:,at,:].transpose(1,2,0)
    return np.stack((value,value))


def run(root_source_read=False):
    if root_source_read is not True:raise PermissionError('842_ROOT_FORECAST_GO_REQUIRED')
    config,fit_root,receipt,fitsha,fit_records=preflight();out=REPO/config['output'];out.mkdir(parents=True,exist_ok=False)
    store(out/'RUN_INTENT.json',dict(scope='DYN842_PRIMARY_FORECAST_ONLY',config_sha256=digest(CONFIG),fit_receipt_sha256=fitsha,
        independent_ACTUALTRAIN='PENDING',quality_authorized=False,final_admission=False))
    files={};civil_files={}
    try:
        from .adapter842.readers import source,native_metadata
        from .adapter842.prefix import build
        from .adapter842.state import bind
        from .adapter842.keys import schedule
        from .forecast842 import block
        from models_v2.gl3v.gibrid.own_lj_io import packet
        sources={tag:source(end,root_read_allowed=True) for tag,end in config['source_endpoints'].items()}
        natives={key:native_metadata(key,root_read_allowed=True) for key in schedule()}
        (out/'native').mkdir();(out/'civil').mkdir();models={}
        for row in receipt['scopes']:
            key=row['prefix_key'];fit=fit_records[key]
            if fit['prefix_key']!=key or fit['config_sha256']!=receipt['config_sha256'] or fit['code_digest']!=receipt['code_digest']:
                raise ValueError('842_FIT_VERSION_BINDING')
            if key not in models:
                prefix=build(sources[row['tag']],np.datetime64(fit['prefix']['cut'],'D'),receipt['config_sha256'],receipt['code_digest'])
                if prefix.cache_key!=key or prefix.past_digest!=fit['prefix']['past_digest']:raise ValueError('842_FIT_SOURCE_PREFIX_CHANGED')
                if fit['result']['status']=='COLD_NO_FIT':model=bind(prefix)
                else:
                    endpoint_certificate(fit['result'])
                    model=bind(prefix,fit['result']['diagonal']['theta'],fit['result']['selected_theta'],fit_passed=True)
                models[key]=model
            metadata={h:natives[f"{row['tag']}_{row['block']}_{h}"] for h in (1,5,22)}
            print('ISSUE',row['tag'],row['block'],flush=True)
            civil,native=block(models[key],sources[row['tag']],metadata,config['tail'],cold_provider)
            name=row['tag']+'_'+row['block']+'.npz';path=out/'civil'/name
            with path.open('xb') as stream:stream.write(packet(civil));stream.flush()
            civil_files[name]=digest(path)
            for delivery,arrays in native.items():
                path=out/'native'/(delivery+'.npz')
                with path.open('xb') as stream:stream.write(packet(arrays));stream.flush()
                files[delivery]=dict(file=str(path.relative_to(out)),sha256=digest(path),fit_prefix_key=key)
            print('FORECAST',row['tag'],row['block'],len(civil['s']),flush=True)
        if len(files)!=54 or len(civil_files)!=18:raise ValueError('842_COMPLETE_FORECAST_DELIVERY')
        store(out/'FORECAST_RECEIPT.json',dict(scope='DYN842_PRIMARY_FORECAST_ONLY',completed=True,files=files,civil_files=civil_files,
            fit_receipt_sha256=fitsha,independent_ACTUALTRAIN='PENDING',fixed_theta_parity='PENDING',
            current_Y_reads=0,quality=False,final_admission=False,source_model_admission=False));return 0
    except BaseException as error:
        store(out/'STOP.json',dict(status='FORECAST_STOP_FIRST_FAILURE',error_type=type(error).__name__,reason=str(error),
            completed_native=files,completed_civil=civil_files,quality=False,final_admission=False));return 1


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--root-source-read',action='store_true');a=p.parse_args()
    if not a.run:print('DEFAULT DENY: completed fit and root forecast GO required; TRAIN gates quality/final')
    else:sys.exit(run(a.root_source_read))

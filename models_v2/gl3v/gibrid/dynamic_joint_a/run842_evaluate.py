"""One support/QUALITY wrapper; no labels before full independent TRAIN release."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from .run842_fit import REPO,digest,store

DOC=REPO/'docs/plany/gibrid';CONFIG=DOC/'prospective_842/CONFIG842_QUALITY.json'


def frozen(path):
    if subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(REPO))],cwd=REPO)!=path.read_bytes():raise ValueError('842_QUALITY_UNCOMMITTED:'+path.name)


def metadata(config,name):
    row=config['metadata'][name]
    if row is None:raise PermissionError('842_METADATA_REQUIRED:'+name)
    path=REPO/row['path'];frozen(path)
    if digest(path)!=row['sha256']:raise ValueError('842_QUALITY_METADATA_CHANGED:'+name)
    return json.loads(path.read_text())


def proof(config,name,fitsha,forecastsha,prefix_keys,delivery_keys):
    row=config[name]
    if row is None:raise PermissionError('842_INDEPENDENT_'+name.upper()+'_REQUIRED')
    path=REPO/row['path'];frozen(path)
    if digest(path)!=row['sha256']:raise ValueError('842_INDEPENDENT_PROOF_CHANGED')
    value=json.loads(path.read_text())
    if value['passed'] is not True or value['fit_receipt_sha256']!=fitsha or value['forecast_receipt_sha256']!=forecastsha:
        raise ValueError('842_INDEPENDENT_VERSION_BINDING')
    if set(value['prefix_keys'])!=set(prefix_keys) or set(value['delivery_keys'])!=set(delivery_keys):raise ValueError('842_FULL_INDEPENDENT_SCOPE_REQUIRED')
    if name=='independent_train' and value.get('independent_training_performed') is not True:raise ValueError('842_SAVED_THETA_REPLAY_IS_NOT_TRAIN')
    return digest(path)


def preflight(mode,root_read=False):
    if root_read is not True:raise PermissionError('842_ROOT_SUPPORT_OR_QUALITY_GO_REQUIRED')
    c=json.loads(CONFIG.read_text());frozen(CONFIG);frozen(Path(__file__).resolve())
    if c['source_endpoints']!={'full':'2016-12-31','T2019':'2018-12-31'}:raise ValueError('842_DEV_ENDPOINTS_ONLY')
    flag='support_read_allowed' if mode=='support' else 'quality_read_allowed'
    if c[flag] is not True:raise PermissionError('842_'+mode.upper()+'_NOT_GRANTED')
    for relative,expected in c['runtime_sha256'].items():
        if digest(REPO/relative)!=expected:raise ValueError('842_QUALITY_RUNTIME_CHANGED:'+relative)
    forecast_path=REPO/c['forecast_root']/'FORECAST_RECEIPT.json';fit_path=REPO/c['fit_root']/'FIT_RECEIPT.json'
    for path in (forecast_path,fit_path):frozen(path)
    forecasts=json.loads(forecast_path.read_text());fit=json.loads(fit_path.read_text())
    from .adapter842.keys import schedule
    definitions=schedule();keys=set(definitions)
    if not forecasts['completed'] or set(forecasts['files'])!=keys or not fit['completed']:raise ValueError('842_COMPLETE_DELIVERY_REQUIRED')
    for key,row in forecasts['files'].items():
        if row['file']!='native/'+key+'.npz' or digest(REPO/c['forecast_root']/row['file'])!=row['sha256']:raise ValueError('842_FORECAST_BYTES_CHANGED')
    if forecasts['fit_receipt_sha256']!=digest(fit_path):raise ValueError('842_FORECAST_FIT_VERSION_CHANGED')
    if len(fit['scopes'])!=18 or fit['delivery_keys']!=54:raise ValueError('842_EXACT18_54_REQUIRED')
    expected={(v['tag'],v['block']) for v in definitions.values()}
    if {(r['tag'],r['block']) for r in fit['scopes']}!=expected:raise ValueError('842_EXACT18_SCHEDULE_REQUIRED')
    versions={r['prefix_key'] for r in fit['scopes']};bindings={}
    if len(versions)!=13:raise ValueError('842_PROVED13_PREFIXES_REQUIRED')
    at={(r['tag'],r['block']):r['prefix_key'] for r in fit['scopes']}
    for key,row in forecasts['files'].items():
        if row['fit_prefix_key']!=at[tuple(key.split('_')[:2])]:raise ValueError('842_DELIVERY_PREFIX_BINDING')
    if mode=='quality':
        if c['current_Y_allowed'] is not True:raise PermissionError('842_CURRENT_Y_NOT_GRANTED')
        for name in ('independent_train','independent_forecast'):
            bindings[name]=proof(c,name,digest(fit_path),digest(forecast_path),versions,keys)
        anchor=metadata(c,'counter_anchor')
        if anchor['counter_after']!=c['counter_before']:raise ValueError('842_CURRENT_COUNTER_ANCHOR')
        before=c['counter_before']
        if type(before) is not int or c['counter_after']!=before+1404:raise ValueError('842_FIXED_1404_EXPOSURE_COUNTER')
    return c,forecasts,fit,bindings


def target_free(key,c,forecasts,fit,lineage):
    from .quality842 import support
    path=REPO/c['forecast_root']/forecasts['files'][key]['file'];record=lineage['records'][key]['native835']
    parent=DOC/record['path']
    if digest(parent)!=record['sha256'] or digest(path)!=forecasts['files'][key]['sha256']:raise ValueError('842_SUPPORT_BODY_CHANGED')
    with np.load(path,allow_pickle=False) as d:
        arrays={field:d[field].copy() for field in ('names','s','forecasts','fitted','prefix_key')}
    with np.load(parent,allow_pickle=False) as d:
        np.testing.assert_array_equal(d['names'],arrays['names']);np.testing.assert_array_equal(d['query_s'],arrays['s'])
        lj=d['query_LJ'].copy()  # No Y, train_v or future target-date projection.
    source=next(r for r in fit['scopes'] if r['prefix_key']==str(arrays['prefix_key']))
    path=REPO/c['fit_root']/source['fit']['path']
    if digest(path)!=source['fit']['sha256']:raise ValueError('842_SUPPORT_FIT_CHANGED')
    past=json.loads(path.read_text())['prefix']
    result=support(arrays['forecasts'],lj,np.asarray(past['active'],bool),bool(arrays['fitted']))
    tag,block,h=key.split('_');return dict(branch=tag,block=block,h=int(h),**result),arrays


def run_support(root_read=False):
    c,forecasts,fit,_=preflight('support',root_read);out=REPO/c['support_output'];out.mkdir(parents=True,exist_ok=False)
    store(out/'RUN_INTENT.json',dict(scope='DYN842_TARGET_FREE_CONTRAST_SUPPORT',config_sha256=digest(CONFIG),current_Y_reads=0))
    from .quality842 import support_gates
    lineage=metadata(c,'lineage');rows=[target_free(k,c,forecasts,fit,lineage)[0] for k in sorted(forecasts['files'])]
    gates=support_gates(rows)
    store(out/'SUPPORT.json',dict(rows=rows,gates=gates,passed=all(g['passed'] for g in gates),current_Y_reads=0,
        forecast_receipt_sha256=digest(REPO/c['forecast_root']/'FORECAST_RECEIPT.json'),bank_entry_from_standalone=False))
    print('SUPPORT',sum(g['passed'] for g in gates),'/6; current Y0')


def run_quality(root_read=False):
    c,forecasts,fit,bindings=preflight('quality',root_read);out=REPO/c['quality_output'];out.mkdir(parents=True,exist_ok=False)
    store(out/'RUN_INTENT.json',dict(scope='DYN842_DEV_QUALITY_ONLY',counter_before=c['counter_before'],ledger_planned=1404,
        config_sha256=digest(CONFIG),independent_proofs=bindings,significance=False,final=False))
    from . import quality842 as math
    from models_v2.gl3v.gibrid import options_quality_io841 as io,pair591 as p
    from models_v2.gl3v.gibrid.screen591 import source
    import pandas as pd
    identity=metadata(c,'old_reference');heads=metadata(c,'old_heads');lineage=metadata(c,'lineage')
    support_path=REPO/c['support_output']/'SUPPORT.json';frozen(support_path)
    if c['support_sha256'] is None or digest(support_path)!=c['support_sha256']:raise ValueError('842_FROZEN_SUPPORT_REQUIRED')
    support=json.loads(support_path.read_text())
    if support['forecast_receipt_sha256']!=digest(REPO/c['forecast_root']/'FORECAST_RECEIPT.json'):
        raise ValueError('842_SUPPORT_VERSION_CHANGED')
    bank=dict(profile='DYN842_J',control_only='DYN842_D',technical_entry=True,independent_proofs=bindings,
        standalone_all24_all6_used_as_entry_filter=False,bank_design_sha256=c['metadata']['bank_design']['sha256'],quality_not_yet_read=True)
    bank_path=REPO/c['metadata']['bank_design']['path'];frozen(bank_path)
    if digest(bank_path)!=c['metadata']['bank_design']['sha256']:raise ValueError('842_PREREGISTERED_BANK_DESIGN_CHANGED')
    store(out/'BANK_ENTRY_PREQUALITY.json',bank)
    if not support['passed']:raise ValueError('842_STANDALONE_CONTRAST_SUPPORT_FAILED_NO_QUALITY')
    frames={tag:source(end) for tag,end in c['source_endpoints'].items()};tables=dict(ledger=[],groups=[]);days=[]
    with (out/'EXPOSURE.jsonl').open('x') as exposure:
        for number,key in enumerate(sorted(forecasts['files']),1):
            flags,arrays=target_free(key,c,forecasts,fit,lineage)
            names,s,y,base=io.load(key,identity['arrays'][key],heads['arrays'][key],lineage['records'][key],identity['old840_exposure'][key])
            np.testing.assert_array_equal(names,arrays['names']);np.testing.assert_array_equal(s,arrays['s'])
            for name,value in zip(('DYN842_D','DYN842_J'),arrays['forecasts']):base[name]=value
            hashes={k:sha256(np.ascontiguousarray(v,dtype='<f8').tobytes()).hexdigest() for k,v in base.items()}
            row=dict(key=key,rules=list(math.RULES),ledger_rows=26,counter_after=c['counter_before']+26*number,
                labels_sha256=sha256(np.ascontiguousarray(y,dtype='<f8').tobytes()).hexdigest(),forecasts_sha256=hashes)
            exposure.write(json.dumps(row,sort_keys=True)+'\n');exposure.flush();os.fsync(exposure.fileno())
            tag,block,h=key.split('_');t=p.query(frames[tag],s,list(names))['t']
            local,daily,checked=math.score(names,s,'Q' not in block,y,base,t)
            if hashes!=checked:raise ValueError('842_EXPOSURE_INPUT_MISMATCH')
            context=dict(branch=tag,block=block,h=int(h))
            for name in tables:tables[name].extend(dict(**context,**r) for r in local[name])
            days.extend(dict(**context,**r) for r in daily);print('SCORE',key,flush=True)
    output={k:pd.DataFrame(v) for k,v in tables.items()};output['days']=pd.DataFrame(days)
    output['decision']=math.decisions(output['ledger'],output['groups'],pd.DataFrame(support['rows']))
    if len(output['ledger'])!=1404 or len(output['decision'])!=6:raise ValueError('842_EXACT1404_6')
    hashes={}
    for name,table in output.items():
        path=out/(name+'.csv')
        with path.open('x') as stream:stream.write(table.to_csv(index=False))
        hashes[path.name]=digest(path)
    store(out/'QUALITY_RECEIPT.json',dict(scope='DYN842_DEV_QUALITY_ONLY',counter_before=c['counter_before'],ledger_rows=1404,
        counter_after=c['counter_after'],outputs_sha256=hashes,exposure_sha256=digest(out/'EXPOSURE.jsonl'),
        passed=int(output['decision'].passed.sum()),bank_entry_independent_of_standalone=True,independent_proofs=bindings,
        H152_compared=False,significance_computed=0,final_panels_read=0))


def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group();g.add_argument('--support',action='store_true');g.add_argument('--quality',action='store_true')
    p.add_argument('--root-read',action='store_true');a=p.parse_args()
    mode='support' if a.support else 'quality' if a.quality else None
    if mode is None:
        print('DEFAULT DENY: support has no Y; QUALITY additionally requires full independent TRAIN and explicit root release');return 0
    # Root denial occurs before reading config/metadata or creating output.
    if not a.root_read:raise PermissionError('842_ROOT_SUPPORT_OR_QUALITY_GO_REQUIRED')
    c=json.loads(CONFIG.read_text());out=REPO/c[mode+'_output'];existed=out.exists()
    try:
        (run_support if mode=='support' else run_quality)(True);return 0
    except BaseException as error:
        if not existed and out.exists() and not (out/'STOP.json').exists():
            store(out/'STOP.json',dict(status='842_STOP_FIRST_FAILURE',phase=mode,error_type=type(error).__name__,reason=str(error),
                automatic_restart=False,partial_exposure_preserved=True,final_admission=False))
        raise


if __name__=='__main__':sys.exit(main())

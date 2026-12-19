"""Bound existing receipts/artifacts before selected-field forecast decoding."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import numpy as np
from . import train_firstcut as base
from .train_allcuts import artifact,scopes


def path(value):
    p=Path(value);return p if p.is_absolute() else base.REPO/p


def snapshot(args):
    if args.root_authorized is not True:raise PermissionError('independent all54 forecast GO absent')
    _,binding=base.preflight(True)
    for name in ('train_forecast.py','train_forecast_io.py','train_forecast_source.py','train_forecast_core.py'):
        p=Path(__file__).parent/name;relative=str(p.relative_to(base.REPO))
        if subprocess.check_output(['git','show','HEAD:'+relative],cwd=base.REPO)!=p.read_bytes():
            raise ValueError('committed independent all54 forecast code required')
        binding[relative]=sha256(p.read_bytes()).hexdigest()
    version=getattr(args,'numerical_version','POLISH1')
    if version not in ('POLISH1','POLISH2'):raise ValueError('registered numerical version required')
    fixed=getattr(args,'fixed_theta_only',False) is True
    train=None if fixed else artifact(args.train_receipt,args.train_sha256)
    fit=artifact(args.fit_receipt,args.fit_sha256);issued=artifact(args.forecast_receipt,args.forecast_sha256)
    if not fixed and (train['completed'] is not True or train['independent_training_performed'] is not True
            or len(train['prefixes'])!=13 or len(train['delivery_keys'])!=54):raise ValueError('independent all13 training required')
    if fit['completed'] is not True or fit['unique_prefixes']!=13 or fit['delivery_keys']!=54:
        raise ValueError('new primary complete13 schedule')
    if (issued['completed'] is not True or len(issued['files'])!=54 or len(issued['civil_files'])!=18
            or issued['fit_receipt_sha256']!=args.fit_sha256 or issued['current_Y_reads']!=0
            or issued['quality'] is not False or issued['final_admission'] is not False
            or issued['numerical_version']!=version):raise ValueError('new primary complete POLISH1 forecast receipt')
    if version=='POLISH2':
        p=path(args.numerical_config).resolve();numerical=artifact(p,args.numerical_config_sha256)
        relative=str(p.relative_to(base.REPO))
        if subprocess.check_output(['git','show','HEAD:'+relative],cwd=base.REPO)!=p.read_bytes():raise ValueError('committed POLISH2 config required')
        original=json.loads((base.REPO/'docs/plany/gibrid/prospective_842/CONFIG842_CENTERED1.json').read_text())
        if numerical['tau']!=1. or numerical['options']!={**original['options'],'gtol':1e-10} or fit['config_sha256']!=args.numerical_config_sha256:
            raise ValueError('same objective tighter POLISH2 config required')
        if not fixed and (train.get('protocol')!='NUMERICAL_POLISH2' or train.get('optimization_gtol')!=1e-10):
            raise ValueError('own completed POLISH2 TRAIN required')
        binding[relative]=args.numerical_config_sha256
    expected=scopes();old_schedule={} if fixed else {(r['tag'],r['block']):r['prefix_key'] for r in train['scopes']}
    if not fixed and set(expected)!=set(old_schedule):raise ValueError('independent18-scope schedule')
    models={};old={};links=[];fitroot=Path(args.fit_receipt).parent
    for row in fit['scopes']:
        key=(row['tag'],row['block']);cut=expected.pop(key);identifier=row['prefix_key']
        p=(fitroot/row['fit']['path']).resolve()
        if not p.is_relative_to(fitroot.resolve()):raise ValueError('fit artifact path containment')
        record=artifact(p,row['fit']['sha256'])
        if record['prefix_key']!=identifier or record['prefix']['cut']!=cut:raise ValueError('new primary cut link')
        if version=='POLISH2' and record['config_sha256']!=args.numerical_config_sha256:raise ValueError('POLISH2 per-fit configuration link')
        independent=None
        if not fixed:
            reference=train['prefixes'][old_schedule[key]];independent=artifact(path(reference['path']),reference['sha256'])
            if (independent['cut']!=cut or independent['past_digest']!=record['prefix']['past_digest']
                    or independent['result']['passed'] is not True):raise ValueError('independent old/new cut/past link')
        if identifier in models and models[identifier]['prefix']['cut']!=cut:raise ValueError('new key aliased cut')
        models[identifier]=record;old[identifier]=independent
        links.append(dict(tag=key[0],block=key[1],prefix_key=identifier,old_prefix_key=old_schedule.get(key),cut=cut))
    if expected or len(models)!=13:raise ValueError('new13/old13 schedule mapping')
    forecastroot=Path(args.forecast_receipt).parent;packets={}
    expected_keys={f"{r['tag']}_{r['block']}_{h}" for r in links for h in (1,5,22)}
    if set(issued['files'])!=expected_keys or (not fixed and set(train['delivery_keys'])!=expected_keys):raise ValueError('exact54 deliveries')
    for row in links:
        name=f"{row['tag']}_{row['block']}.npz";p=forecastroot/'civil'/name
        packets['civil/'+name]=(p,issued['civil_files'][name])
    expected_prefix={f"{r['tag']}_{r['block']}_{h}":r['prefix_key'] for r in links for h in (1,5,22)}
    for key,row in issued['files'].items():
        if row['fit_prefix_key']!=expected_prefix[key]:raise ValueError('delivery receipt fit-prefix link')
        p=(forecastroot/row['file']).resolve()
        if not p.is_relative_to(forecastroot.resolve()):raise ValueError('forecast artifact path containment')
        packets[key]=(p,row['sha256'])
    # All72 whole opaque hashes before any np.load or source data reader.
    for p,digest in packets.values():
        if sha256(p.read_bytes()).hexdigest()!=digest:raise ValueError('forecast packet changed before decoder')
    return binding,train,fit,issued,models,old,links,packets


def decode(entry,fields):
    p,digest=entry;body=p.read_bytes()
    if sha256(body).hexdigest()!=digest:raise ValueError('loaded forecast bytes changed')
    from io import BytesIO
    with np.load(BytesIO(body),allow_pickle=False) as arrays:
        return {key:arrays[key] for key in fields}

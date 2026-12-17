"""Carry accepted first POLISH1 exactly; polish only the remaining12 old points."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from .run842_fit import REPO,digest
from .run842_forecast import frozen,endpoint_certificate
from . import run842_fit_polish as base

CONFIG=REPO/'docs/plany/gibrid/prospective_842/CONFIG842_POLISH1_ALL.json'
FIELDS=('cut','start','past_digest','counts','active','location','pi','key_counts','civil_counts')


def preflight():
    frozen(CONFIG);frozen(Path(__file__).resolve());c=json.loads(CONFIG.read_text())
    if c['all_cuts_allowed'] is not True:raise PermissionError('842_STRICT_FIRST_PAIRED_PASS_REQUIRED')
    original,_,_,old=base.preflight(False)
    if digest(base.CONFIG)!=c['first_config_sha256']:raise ValueError('842_CARRY_FIRST_CONFIG')
    for key in ('tau','options','source_endpoints','coverage_start','card_path','card_sha256','old_fit_root','old_fit_receipt_sha256'):
        if c[key]!=original[key]:raise ValueError('842_CARRY_SCIENTIFIC_SETTING:'+key)
    for path,expected in c['runtime_sha256'].items():
        if digest(REPO/path)!=expected:raise ValueError('842_CARRY_RUNTIME_CHANGED:'+path)
    for name in ('first_receipt','first_fit','first_parity'):
        record=c[name]
        if record is None:raise PermissionError('842_CARRY_PROOF_REQUIRED:'+name)
        path=REPO/record['path'];frozen(path)
        if digest(path)!=record['sha256']:raise ValueError('842_CARRY_PROOF_CHANGED:'+name)
    receipt=json.loads((REPO/c['first_receipt']['path']).read_text())
    if not receipt['completed'] or not receipt['first_test_only'] or receipt['unique_prefixes']!=1 or receipt['delivery_keys']!=6 or len(receipt['scopes'])!=2:
        raise ValueError('842_CARRY_ACCEPTED_FIRST_SCOPE')
    if receipt['config_sha256']!=c['first_config_sha256'] or receipt['old_fit_receipt_sha256']!=c['old_fit_receipt_sha256']:
        raise ValueError('842_CARRY_FIRST_VERSION')
    expected={(tag,'2015Q1') for tag in ('full','T2019')}
    if {(r['tag'],r['block']) for r in receipt['scopes']}!=expected:raise ValueError('842_CARRY_FIRST_BRANCHES')
    if {r['fit']['sha256'] for r in receipt['scopes']}!={c['first_fit']['sha256']}:raise ValueError('842_CARRY_FIRST_BODY')
    parity=json.loads((REPO/c['first_parity']['path']).read_text())
    if (parity['passed'] is not True or parity['forecast_comparison_passed'] is not True
            or parity['input_sha256'].get(c['first_fit']['path'])!=c['first_fit']['sha256']):
        raise ValueError('842_CARRY_STRICT_FIRST_PARITY')
    runtime=dict(c['runtime_sha256']);runtime[str(Path(__file__).resolve().relative_to(REPO))]=digest(__file__)
    code=sha256(json.dumps(runtime,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return c,digest(CONFIG),code,old,receipt


def carry_endpoint(first,prefix,prepared,tau,options,provenance):
    from .run842_fit_centered import equivalent_prepared
    for field in FIELDS:
        if not np.array_equal(getattr(prefix,field),first['prefix'][field]):raise ValueError('842_CARRY_FIRST_PREFIX:'+field)
    if not equivalent_prepared(prefix.prepared,prepared):return None
    endpoint_certificate(first['result'])
    for name in ('diagonal','full'):
        point=first['result'][name];free=np.r_[np.arange(17),np.arange(35,222)] if name=='diagonal' else np.arange(222)
        g=np.asarray(point['gradient'],float)
        if abs(g[free]).max()>options['gtol'] or point['iterations']>options['maxiter']:raise ValueError('842_CARRY_STRICT_ORIGINAL_CERTIFICATE')
    return dict(first['result'],carried_first=True,carry_source=provenance,no_first_repolish=True)


def run(root_source_read=False):
    if root_source_read is not True:raise PermissionError('842_CARRY_ROOT_GO_REQUIRED')
    c,cfgsha,codesha,old,receipt=preflight()
    from .adapter842.readers import source,native_metadata
    from .adapter842.prefix import build
    from .run842_fit_centered import equivalent_prepared
    first={};sources={};cached=[];carried=[]
    def load(end):
        if not first:
            if not (REPO/c['output']/'RUN_INTENT.json').exists():raise ValueError('842_CARRY_INTENT_BEFORE_DECODE')
            if digest(REPO/c['first_fit']['path'])!=c['first_fit']['sha256']:raise ValueError('842_CARRY_FIRST_CHANGED_BEFORE_DECODE')
            first.update(json.loads((REPO/c['first_fit']['path']).read_text()))
            if (first['config_sha256']!=receipt['config_sha256'] or first['code_digest']!=receipt['code_digest']
                    or first['prefix_key']!=receipt['scopes'][0]['prefix_key']):
                raise ValueError('842_CARRY_FIRST_RESULT_VERSION')
        value=source(end,root_read_allowed=True);sources[end]=value;return value
    def polisher(previous,prepared,tau,options):
        if not cached:
            view=build(sources['2018-12-31'],np.datetime64(first['prefix']['cut'],'D'),cfgsha,codesha)
            for field in FIELDS:
                if not np.array_equal(getattr(view,field),first['prefix'][field]):raise ValueError('842_CARRY_FIRST_SOURCE:'+field)
            cached.append(view)
        if equivalent_prepared(cached[0].prepared,prepared):
            if carried:raise ValueError('842_CARRY_FIRST_DUPLICATED')
            result=carry_endpoint(first,cached[0],prepared,tau,options,dict(c['first_fit'],receipt_sha256=c['first_receipt']['sha256']))
            carried.append(True);return result
        return base.polish(previous,prepared,tau,options)
    return base.execute(c,cfgsha,codesha,old,load,lambda key:native_metadata(key,root_read_allowed=True),True,polisher)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--root-source-read',action='store_true');a=p.parse_args()
    if not a.run:print('DEFAULT DENY: carry-FIRST all13 preparation; strict first parity/root GO pending')
    else:sys.exit(run(a.root_source_read))

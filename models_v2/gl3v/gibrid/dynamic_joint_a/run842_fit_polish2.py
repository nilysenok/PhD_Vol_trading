"""POLISH2: continue all13 OWN saved POLISH1 D/FULL endpoints, same J/tau."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from .run842_fit import REPO,digest
from .run842_forecast import frozen
from . import run842_fit_polish as base

CONFIG=REPO/'docs/plany/gibrid/prospective_842/CONFIG842_POLISH2.json'


def preflight():
    frozen(CONFIG);frozen(Path(__file__).resolve());c=json.loads(CONFIG.read_text())
    original_path=REPO/c['parent_config']['path'];frozen(original_path)
    if digest(original_path)!=c['parent_config']['sha256']:raise ValueError('842_POLISH2_PARENT_CONFIG')
    oldconfig=json.loads(original_path.read_text())
    for key in ('tau','source_endpoints','coverage_start','card_path','card_sha256'):
        if c[key]!=oldconfig[key]:raise ValueError('842_POLISH2_SCIENTIFIC_SETTING:'+key)
    if c['options']!={**oldconfig['options'],'gtol':1e-10}:raise ValueError('842_POLISH2_ONLY_GTOL_CHANGED')
    card=REPO/c['card_path'];frozen(card)
    if digest(card)!=c['card_sha256']:raise ValueError('842_POLISH2_ORIGINAL_CARD')
    for relative,expected in c['runtime_sha256'].items():
        if digest(REPO/relative)!=expected:raise ValueError('842_POLISH2_RUNTIME_CHANGED:'+relative)
    failure=REPO/c['preserved_failure']['path'];frozen(failure)
    if digest(failure)!=c['preserved_failure']['sha256']:raise ValueError('842_POLISH2_PRESERVED_FAILURE')
    path=REPO/c['old_fit_root']/'FIT_RECEIPT.json';frozen(path)
    if digest(path)!=c['old_fit_receipt_sha256']:raise ValueError('842_POLISH2_PARENT_RECEIPT')
    old=json.loads(path.read_text())
    from .adapter842.keys import schedule
    expected={(v['tag'],v['block']) for v in schedule().values()}
    if (not old['completed'] or len(old['scopes'])!=18 or old['delivery_keys']!=54
        or len({r['prefix_key'] for r in old['scopes']})!=13
        or {(r['tag'],r['block']) for r in old['scopes']}!=expected
        or old['config_sha256']!=c['parent_config']['sha256']):raise ValueError('842_POLISH2_COMPLETE_PARENT13_18_54')
    for row in old['scopes']:
        if row['fit']['path']!='fits/'+row['prefix_key']+'.json':raise ValueError('842_POLISH2_PARENT_FIT_PATH')
        path=REPO/c['old_fit_root']/row['fit']['path'];frozen(path)
        if digest(path)!=row['fit']['sha256']:raise ValueError('842_POLISH2_PARENT_POINT_CHANGED')
    runtime=dict(c['runtime_sha256']);runtime[str(Path(__file__).resolve().relative_to(REPO))]=digest(__file__)
    return c,digest(CONFIG),sha256(json.dumps(runtime,sort_keys=True,separators=(',',':')).encode()).hexdigest(),old


def execute(c,cfgsha,codesha,old,source_reader,native_reader):
    sources={}
    def load(end):
        if end not in sources:sources[end]=source_reader(end)
        return sources[end]
    return base.execute(c,cfgsha,codesha,old,load,native_reader,True,base.polish)


def run(root_source_read=False):
    if root_source_read is not True:raise PermissionError('842_POLISH2_SEPARATE_ROOT_GO_REQUIRED')
    c,cfgsha,codesha,old=preflight()
    from .adapter842.readers import source,native_metadata
    return execute(c,cfgsha,codesha,old,lambda end:source(end,root_read_allowed=True),
        lambda key:native_metadata(key,root_read_allowed=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--root-source-read',action='store_true');a=p.parse_args()
    if not a.run:print('DEFAULT DENY: POLISH2 all13 OWN endpoints; original FAIL and tolerance retained')
    else:sys.exit(run(a.root_source_read))

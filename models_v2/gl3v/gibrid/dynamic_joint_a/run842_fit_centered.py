"""One controlled same-objective numerical recovery; original fit remains immutable."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from .run842_fit import REPO,digest,execute

CONFIG=REPO/'docs/plany/gibrid/prospective_842/CONFIG842_CENTERED1.json'


def preflight():
    config=json.loads(CONFIG.read_text());old=REPO/config['original_config_path'];failure=REPO/config['resume_diagonal_path']
    for path in (Path(__file__).resolve(),CONFIG,REPO/config['card_path'],old,failure):
        if subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(REPO))],cwd=REPO)!=path.read_bytes():
            raise ValueError('842_CENTERED_COMMITTED_INPUT_REQUIRED')
    if digest(old)!=config['original_config_sha256'] or digest(failure)!=config['resume_diagonal_sha256']:
        raise ValueError('842_ORIGINAL_FAILURE_IDENTITY_CHANGED')
    if digest(REPO/config['card_path'])!=config['card_sha256']:raise ValueError('842_ORIGINAL_CARD_CHANGED')
    baseline=json.loads(old.read_text())
    for field in ('tau','options','source_endpoints','coverage_start','card_path','card_sha256'):
        if config[field]!=baseline[field]:raise ValueError('842_SCIENTIFIC_SETTING_CHANGED:'+field)
    if config['scope']!='DYN842_RAW_DEV_FIT_CENTERED_ONLY' or config['output']!='docs/plany/gibrid/early_842_fit_centered1':
        raise ValueError('842_SEPARATE_RECOVERY_SCOPE_REQUIRED')
    for relative,expected in config['runtime_sha256'].items():
        if digest(REPO/relative)!=expected:raise ValueError('842_CENTERED_RUNTIME_CHANGED:'+relative)
    runtime=dict(config['runtime_sha256']);runtime[str(Path(__file__).resolve().relative_to(REPO))]=digest(__file__)
    from hashlib import sha256
    code=sha256(json.dumps(runtime,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return config,digest(CONFIG),code,failure


def equivalent_prepared(a,b):
    return (a.names==b.names and a.observation_count==b.observation_count and a.key_count==b.key_count
        and len(a.batches)==len(b.batches) and all(x.day==y.day and x.typed_keys==y.typed_keys
            and np.array_equal(x.indices,y.indices) and np.array_equal(x.logs,y.logs) for x,y in zip(a.batches,b.batches)))


def run(root_source_read=False):
    if root_source_read is not True:raise PermissionError('842_CENTERED_ROOT_GO_REQUIRED')
    config,cfgsha,codesha,saved_path=preflight()
    from .adapter842.readers import source,native_metadata
    from .adapter842.prefix import build
    from .centered_optimizer import solve
    sources={};resumed=[];saved={}
    def load(end):
        if not saved:
            if not (REPO/config['output']/'RUN_INTENT.json').exists():raise ValueError('842_INTENT_BEFORE_RESUME_DECODE')
            saved.update(json.loads(saved_path.read_text()))
        value=source(end,root_read_allowed=True);sources[end]=value;return value
    def solver(prepared,start,cut,tau,options):
        resume=None
        if cut==saved['prefix']['cut']:
            if resumed:raise ValueError('842_DUPLICATE_ORIGINAL_RESUME')
            view=build(sources['2018-12-31'],np.datetime64(cut,'D'),cfgsha,codesha)
            if view.past_digest!=saved['prefix']['past_digest'] or not equivalent_prepared(view.prepared,prepared):
                raise ValueError('842_RESUME_PAST_PREFIX_MISMATCH')
            for field in ('counts','active','location','pi','key_counts','civil_counts'):
                if not np.array_equal(getattr(view,field),saved['prefix'][field]):raise ValueError('842_RESUME_SOURCE_CHANGED:'+field)
            resume=saved['result']['diagonal']
            if not np.array_equal(view.location,saved['result']['location']) or np.any(np.asarray(resume['theta'])[17:35]!=0):
                raise ValueError('842_RESUME_DIAGONAL_COORDINATES')
            if resume['iterations']!=244 or resume['scipy_status']!=2 or not resume['original_certificate_equal']:
                raise ValueError('842_RESUME_NOT_FIXED_PRECISION_FAILURE')
            resumed.append(True)
        return solve(prepared,start,cut,tau,options,resume_diagonal=resume)
    return execute(config,REPO/config['output'],cfgsha,codesha,load,
        lambda key:native_metadata(key,root_read_allowed=True),solver)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--root-source-read',action='store_true');a=p.parse_args()
    if not a.run:print('DEFAULT DENY: one centered recovery only after root commit/GO')
    else:sys.exit(run(a.root_source_read))

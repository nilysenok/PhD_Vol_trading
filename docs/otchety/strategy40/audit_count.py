"""C131 search count at a fixed cutoff. No market data or prior trading results."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

from audit_c131 import HERE, BASE, NAMES, demand, lines, read

DIAP = HERE.parents[3]/'PhD_Vol_trading_gl3v_diap'
OLD = 'de2b4d2bfdb421b591190b55601a4bffa22e52d2'
NOW = 'd1aaf05365a5bb4df5b986ab7c3353401077362d'
FOLDER = 'docs/plany/diap/cel'
STAT = 'docs/plany/diap/state/saved_counts_128_R.md'
N0 = {'S5':9459,'S6':11075}
PINS = {
    'author_01':'297ec807e698b7c28aefd80cc6bc410a5d35f36f256aa493f54ca15d316cd04e',
    'author_02':'71a23c6dad502e0540eb5e73b44766d57cb290f001ef698b78b0238dbeec4478',
    'independent_02':'725b1e23391177559487c031c545da31f793ce167ac090809bc8229444e13478',
}


def git(*args):
    return subprocess.check_output(['git','-C',str(DIAP),*args]).decode().strip()


def snapshot():
    paths = [FOLDER, STAT, *['scripts/diap/'+k+'.py' for k in ('c_otchet','c_reestr','c_dannye')]]
    git('merge-base','--is-ancestor',OLD,NOW)
    demand(git('rev-parse','HEAD') == NOW, 'old checkout changed')
    ids = {p:git('rev-parse',OLD+':'+p) for p in paths}
    demand(ids[FOLDER]=='da6bb4e573169d4518076257a585c9e6f1af8045'
           and ids[STAT]=='b19fb8a342f29d3a11eb6d0e8dce1eb2fb260a44', 'old snapshot')
    demand(all(git('rev-parse',NOW+':'+p)==ids[p] for p in paths), 'tree mismatch')
    demand(not git('log','--format=%H',OLD+'..'+NOW,'--',*paths), 'intervening changes')
    names = [name for name in git('ls-tree','-r','--name-only',NOW,FOLDER).splitlines()
             if name.startswith(FOLDER+'/prosmotry_') and name.endswith(('_S5.csv','_S6.csv'))]
    demand([sum(p.endswith(k+'.csv') for p in names) for k in N0]==[145,142], 'registry scope')
    exact = [FOLDER+'/prosmotry_*.csv',FOLDER+'/reestr.csv',*paths[1:]]
    demand(not git('status','--porcelain','--untracked-files=all','--',*exact), 'dirty ledger')
    return ids


def follow(root, name, pin, seen):
    role,attempt = name.split('_')
    log = lines(read(root/'run.jsonl',pin))
    demand(log[0]['role']==role and log[0]['attempt']==attempt and
           log[0]['go']==sha256(read(HERE/(root.name+'.json'))).hexdigest(), 'grant')
    base = root/role
    raw = read(base/'selected/lifecycle.jsonl')
    journal = lines(raw)
    ids = [r for r in journal if r['status']=='START']
    demand(ids == [r['start'] for r in log if r['event']=='CALL'], 'call inventory')
    result = dict(log=pin, lifecycle=sha256(raw).hexdigest(), starts=len(ids))
    if name=='author_01':
        demand([r['event'] for r in log]==['START','BOOT','ERROR'] and not ids and
               [r['status'] for r in journal]==['RUN_START','RUN_ERROR'] and
               not (base/'attempts.csv').exists(), 'unexpected attempt')
        return result
    demand([r['event'] for r in log]==['START','BOOT']+['CALL']*8+['PUBLISHED','SUCCESS']
           and [r['name'] for r in ids]==NAMES and [r['status'] for r in journal]==
           ['RUN_START']+['START','SUCCESS']*8+['RUN_SUCCESS'], 'gaps')
    files = log[-2]['binding']
    demand(files['selected/lifecycle.jsonl']==result['lifecycle'], 'lifecycle pin')
    csv = read(base/'attempts.csv',files['attempts.csv']).splitlines(keepends=True)
    demand(len(csv)==9, 'CSV row count')
    result.update(csv=files['attempts.csv'],keys=[])
    for i,rec in enumerate(ids,1):
        aid = rec['attempt_id']
        demand(aid not in seen and rec['role']==role and rec['strategy']=='S6' and
               rec['run_id']==log[1]['run'] and journal[2*i]['attempt_id']==aid, 'duplicate or unbound')
        seen.add(aid)
        folder = 'id_'+rec['name'].encode().hex()+'_'+aid
        demand(json.loads(read(base/'selected'/folder/'START.json'))==rec, 'START.json')
        demand(sha256(b''.join(csv[:i+1])).hexdigest()==log[i+1]['registry'], 'CSV prefix')
        label = csv[i].decode()
        demand(label.startswith(str(i)+','+rec['name']+'; START; R T-S6; ') and
               all(k+'='+rec[k] in label for k in ('attempt_id','run_id','provenance_sha256')), 'CSV')
        result['keys'].append([role,rec['run_id'],aid,rec['name']])
    return result


def freeze(out):
    def record(event,**fields):
        print(json.dumps(dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields),
                         sort_keys=True),file=out,flush=True)
        os.fsync(out.fileno())
    record('START',code=sha256(Path(__file__).read_bytes()).hexdigest(),base=OLD,tip=NOW)
    try:
        ids = snapshot()
        required = {'C131_'+n for n in PINS}
        demand({p.stem for p in HERE.glob('C131_*_[0-9][0-9].json')}==required and
               {p.name for p in BASE.glob('C131_*')}==required, 'role set')
        seen = set()
        runs = {name:follow(BASE/('C131_'+name),name,pin,seen) for name,pin in PINS.items()}
        demand(len(seen)==16, 'continuation')
        result = dict(N0, S6=N0['S6']+len(seen))
        record('PASS',frozen=ids,prior=N0,roles=runs,current=result,N0=sum(N0.values()),N=sum(result.values()))
    except BaseException as e:
        record('ERROR',error=str(e)[:200])
        raise


if __name__ == '__main__':
    with (HERE/'C131_COUNT_02.jsonl').open('x') as out:
        freeze(out)

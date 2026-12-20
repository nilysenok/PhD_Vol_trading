"""Insert all eleven Y projections at their chronological position before round 173."""
from pathlib import Path
from unittest.mock import patch
import os
import runpy
import sys
import subprocess
import json
import numpy as np
import flow3
from flow3 import HERE,s,corr,ABC,digest,demand,log_entries
sys.path.insert(0,str(HERE/'payments'))
import yscore
import payreport173

old_freeze = flow3.freeze
old_previous = flow3.previous
Y = HERE/'payments'


def freeze(n):
    demand(173<=n<=189,'after Y')
    fixed = old_freeze(n)
    payreport173.read()
    files = {f for f in Y.iterdir() if f.is_file() and f.suffix in ('.md','.py','.json','.jsonl')}
    files.update(HERE/f for f in ('PAYOUT173.md','CHECKPAY173.md','EXPOSURE171.md',
                                  'ALLOWPAY173.md','logPAY173.jsonl','AUDIT172.md'))
    review = (Y/'REVIEW.md').read_text()
    for i in range(5):
        seq = list(map(json.loads,(Y/f'log{i}.jsonl').read_text().splitlines()))
        demand(seq[-1]['event']=='COMPLETE' and seq[-1]['result']==digest(Y/f'out{i}.json'),'Y')
        demand(seq[-1]['result'] in (Y/f'VERIFY{i}.md').read_text() and
               seq[-1]['result'] in review and '## Влияние поправки' in (Y/f'REPORT{i}.md').read_text(),'Y review')
        for path,sha in seq[0]['files'].items():
            f = Y/path
            actual = (flow3.pin3.hashlib.sha256(b''.join(f.read_bytes().splitlines(keepends=True)[:24])).hexdigest()
                      if path=='../RESULTS.csv' else digest(f))
            demand(actual==sha,path)
    for args in (['ls-files','--error-unmatch','--'],['diff','--exit-code','HEAD','--']):
        subprocess.run(['git',*args,*map(str,sorted(files))],cwd=HERE,check=True,stdout=subprocess.DEVNULL)
    fixed.update({os.path.relpath(f,HERE):digest(f) for f in sorted(files)})
    return fixed


def through_y(index):
    source = s.ROOT/'172'/json.loads((HERE/'log172.jsonl').read_text().splitlines()[0])['attempt']
    history = old_previous(172,source,index)
    corr.append(history,index,s.ROOT,172,HERE,'172')
    history = yscore.add_y(history,index,4)
    trials,universe,repeats = history
    names = [f'Y{g}{k}' for g,keys in enumerate(yscore.CANDIDATES) for k in keys]
    demand(len(trials)==1229 and len(universe)==484 and list(universe)[-11:]==names,'Y history')
    demand(repeats==6 and np.isfinite(trials).all() and np.std(trials)>0,'prior dispersion')
    return history


def previous(n,folder,index):
    history = through_y(index)
    for i in range(173,n+1):
        for run in sorted((s.ROOT/str(i)).iterdir()):
            if run==folder or not run.is_dir():
                continue
            events = log_entries(run)
            if events[-1]['event']=='STOP':
                trials,universe,repeats = history
                history = trials,universe,repeats+sum(row.get('name') in tuple(ABC)
                    for row in events if row['event']=='PAIR_AGREES')
            else:
                demand(i<n and events[-1]['event']=='COMPLETE','terminal')
        if i<n:
            corr.append(history,index,s.ROOT,i,HERE,str(i))
    trials,universe,repeats = history
    demand(len(trials)==1229+3*(n-173) and len(universe)==484+3*(n-173),'history size')
    demand(all(v.index.isin(index).all() for v in universe.values()),'prior dates')
    demand(np.isfinite(trials).all() and np.std(trials)>0,'prior dispersion')
    return history


def describe(f,books,result,ledger,number,history):
    step = (number-172)*3
    demand(set(result)==set(ABC),'slots')
    return yscore.describe(f,books,result,history,str(number),3293+step,1229+step,483+step)


if __name__=='__main__':
    script = sys.argv.pop(1)
    demand(script.isidentifier() and (HERE/(script+'.py')).is_file(),'execution module')
    with patch.object(flow3,'previous',previous),patch.object(flow3,'describe',describe), \
         patch.object(flow3,'freeze',freeze):
        runpy.run_module(script,run_name='__main__')

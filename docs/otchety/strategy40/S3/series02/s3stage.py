"""Plan 2. Reuse the pinned executor from 70 without changing any past evidence."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import csv
import importlib
import json
import os
import subprocess
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0,str(PARENT))
import mixed
import series
import event_grid
import order_gate
from series import log_entries, projection, ROOT, ABC, r, o
from panel70 import demand, digest, DEST

sys.path.insert(0,str(HERE))
book70 = r.book
limits70 = r.stats70._bootstrap_limits


def freeze(number):
    tracked = r.paths() + [PARENT/name for name in (
        'DESIGN.md','PROTOCOL.md','RESULTS.csv','attempt02.jsonl','REVIEW.md','ANALYSIS.md',
        'CANDIDATES.csv','SIZE.md')] + sorted(HERE.glob('*.py')) + [HERE/name for name in (
            'ANALYSIS.md','PLAN.csv','RESULTS.csv',f'CARD{number}.md',f'CRIT{number}.md',
            f'ALLOW{number}.md')]
    for where,count in ((PARENT,40),(HERE,number-110)):
        rows = list(csv.DictReader((where/'RESULTS.csv').open()))
        demand(len(rows)==count and 110<=number<=149,'round order')
        plan = digest(where/'PLAN.csv')
        for num,row in enumerate(rows,1):
            demand(int(row['round'])==num and row['plan_sha256']==plan,'history')
            for label in ('report','verification'):
                path = where/row[label]
                demand(digest(path)==row[label+'_sha256'],'historical evidence')
                tracked.append(path)
    demand(digest(PARENT/'RESULTS.csv') in (PARENT/'REVIEW.md').read_text(),'series 1')
    tracked += sorted(HERE.glob('BLOCK*.md'))
    for cmd in (['ls-files','--error-unmatch','--'],['diff','--exit-code','HEAD','--']):
        subprocess.run(['git', *cmd, *map(str, tracked)], cwd=HERE, check=True, stdout=subprocess.DEVNULL)
    return {os.path.relpath(f,HERE):digest(f) for f in tracked}


def limits(values):
    return dict(limits70(values),q3=r.stats70._number(np.partition(values,2)[2]))


def previous(number, folder, index):
    past = pd.read_csv(r.PAST[0],usecols=['strat','sharpe'])
    trials = list(past.loc[past.strat=='S3','sharpe'].dropna())
    for file in r.PAST[1:]:
        data = json.loads(file.read_text())
        demand(len(data)==3,file.name)
        trials.extend(v['metrics']['full']['sharpe'] for v in data.values())
    u = pd.read_parquet(DEST/'u6.parquet')
    demand(u.shape==(1765,310) and u.index.as_unit('ns').equals(index.as_unit('ns')), 'U6')
    universe = {k:u[k].dropna() for k in u.columns.levels[0]}
    repeats = 3
    for i in range(70,number+1):
        parent = ROOT/str(i)
        if i==70:
            done = [r.OUT/'02']
        else:
            done = []
            for run in sorted(parent.iterdir()):
                if run==folder or not run.is_dir():
                    continue
                entries = log_entries(run)
                if entries[-1]['event']=='COMPLETE':
                    done.append(run)
                else:
                    demand(entries[-1]['event']=='STOP','unfinished run')
                    repeats += sum(row.get('name') in tuple(ABC) for row in entries if row['event']=='PAIR_AGREES')
        demand(len(done)==int(i<number),'previous round')
        for path in done:
            entries = log_entries(path)
            log = (PARENT if i<=109 else HERE)/('attempt02.jsonl' if i==70 else f'log{i}.jsonl')
            demand(digest(log)==digest(path/'journal.jsonl'),'journal')
            demand(entries[-1]['result']==digest(path/'result.json')==digest((PARENT if i<=109 else HERE)/f'out{i}.json'),'result')
            result = json.loads((path/'result.json').read_text())['candidates']
            pins = {row['name']:row['output'] for row in entries if row['event']=='PAIR_AGREES'}
            for key in ABC:
                trials.append(result[key]['metrics']['close']['full']['sharpe'])
                archive = path/(key+'.npz')
                demand(digest(archive)==pins[key], 'U6 history')
                universe[str(i)+key] = projection(archive,u.index)
    demand(len(universe)==155+3*(number-70),'projections')
    return trials,universe,repeats


def signals(g,n):
    modules = [importlib.import_module(prefix+str(n)) for prefix in ('rules','peer')]
    result = {'K0':g['k'],'K1':g['k']}
    for j in range(len(o.T)):
        t = np.flatnonzero(np.isfinite(g['o'][:,j]))
        continuous = g['right'][:,j].copy()
        # If a whole right-free interval is missing, it must still interrupt an extension.
        gaps = np.flatnonzero(np.diff(t)>1)
        for i in gaps:
            if not g['k'][t[i+1],j] and not continuous[t[i]+1:t[i+1]].all():
                continuous[t[i+1]] = False
        args = [t,g['hours'][t]] + [g[key][t,j] for key in ('o','h','l','c','k')] + [continuous[t]]
        a,b = (m.signals(*args) for m in modules)
        demand(a.keys()==b.keys() and set(ABC)<=set(a),'signal keys')
        ix = np.searchsorted(t,np.arange(len(g['k'])),side='right')
        for k,rise in a.items():
            np.testing.assert_array_equal(rise,b[k],err_msg=f'{k} {j}')
            demand(rise.dtype==bool and rise.shape==t.shape,'shape')
            result.setdefault(k,np.zeros_like(g['k']))[:,j] = np.r_[False,rise][ix]
    return result


def book(f,g,signal,key,delays):
    if key in ('K0','K1'):
        return book70(f,g,signal,key,delays)
    one,two = order_gate.restrict(g['k'])
    with one,two:
        w,x,d = book70(f,g,signal,key,delays)
    demand(not ((x['orders']>0)&~g['k']).any(),'order without k')
    return w,x,d


def main(n,attempt,setup=None):
    with ExitStack() as stack:
        for obj,key,fn in ((series,'previous',previous),(series,'freeze',freeze),
                           (r.stats70,'_bootstrap_limits',limits),(r,'grid',event_grid.grid),
                           (series,'decompose',event_grid.parts),(series,'signals',signals),
                           (r,'book',book)):
            stack.enter_context(patch.object(obj,key,fn))
        if setup:
            setup(stack)
        series.main(n,attempt)


if __name__=='__main__':
    main(int(sys.argv[1]),sys.argv[2])

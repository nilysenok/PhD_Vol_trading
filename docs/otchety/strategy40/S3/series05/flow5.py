"""Preserve earlier ledgers, register 230–269 after all previous X and Y outcomes."""
from pathlib import Path
from unittest.mock import patch
import csv
import json
import os
import runpy
import sys
import subprocess
import numpy as np
import pin5

HERE = Path(__file__).resolve().parent
FOURTH = HERE.parent/'series04'
sys.path.insert(0,str(FOURTH))
import flow4
import after172
from after172 import flow3,yscore,corr,ABC,digest,demand,s,log_entries
sys.path.insert(0,str(HERE))


def freeze(n):
    demand(230<=n<=269 and pin5.check()==n-230,'chronology')
    demand(flow4.pin4.check()==40 and flow3.pin3.check()==40,'third and fourth series')
    last = json.loads((FOURTH/'log229.jsonl').read_text().splitlines()[0])
    files = {(FOURTH/k).resolve() for k in last['files']}
    for folder in (FOURTH,HERE):
        files.update(folder.glob('*.py'))
        files.update(folder.glob('BLOCK*.md'))
        files.update(folder/k for k in ('PLAN.csv','ANALYSIS.md','RESULTS.csv'))
        for row in csv.DictReader((folder/'RESULTS.csv').open()):
            demand(row['plan_sha256']==digest(folder/'PLAN.csv'),'plan')
            for label in ('report','verification'):
                path = folder/row[label]
                demand(row[label+'_sha256']==digest(path),'record')
                files.add(path)
    files.update(FOURTH/k for k in ('REVIEW.md','CANDIDATES.csv','DIAGNOSTICS.md',
                                   'log229.jsonl','out229.json'))
    files.update(HERE/f'{label}{n}.md' for label in ('CARD','CRIT','ALLOW'))
    for folder in (HERE.parent,flow3.S2,flow4.THIRD,FOURTH):
        demand(digest(folder/'RESULTS.csv') in (folder/'REVIEW.md').read_text(),'prior review')
    for args in (['ls-files','--error-unmatch','--'],['diff','--exit-code','HEAD','--']):
        subprocess.run(['git',*args,*map(str,sorted(files))],cwd=HERE,check=True,stdout=subprocess.DEVNULL)
    return {os.path.relpath(f,HERE):digest(f) for f in sorted(files)}


def prior(index):
    path = s.ROOT/'229'/json.loads((FOURTH/'log229.jsonl').read_text().splitlines()[0])['attempt']
    history = flow4.previous(229,path,index)
    corr.append(history,index,s.ROOT,229,FOURTH,'229')
    trials,universe,repeats = history
    demand(len(trials)==1400 and len(universe)==655 and repeats==6,'pre-230')
    demand(list(universe)[-3:]==['229A','229B','229C'],'229 tail')
    return history


def previous(n,folder,index):
    history = prior(index)
    for i in range(230,n+1):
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
    demand(len(trials)==1400+3*(n-230) and len(universe)==655+3*(n-230),'history size')
    demand(all(v.index.isin(index).all() for v in universe.values()),'prior dates')
    demand(np.isfinite(trials).all() and np.std(trials)>0,'prior dispersion')
    return history


def describe(f,books,result,ledger,number,history):
    step = (number-229)*3
    demand(set(result)==set(ABC),'slots')
    return yscore.describe(f,books,result,history,str(number),3464+step,1400+step,654+step)


old_limits = flow3.limits


def limits(values):
    return dict(old_limits(values),q1=flow3.r.stats70._number(np.min(values)))


if __name__=='__main__':
    script = sys.argv.pop(1)
    demand(script.isidentifier() and any((p/(script+'.py')).is_file() for p in (HERE,FOURTH)),'module')
    with patch.object(flow3,'previous',previous),patch.object(flow3,'describe',describe), \
         patch.object(flow3,'freeze',freeze),patch.object(flow3,'limits',limits):
        runpy.run_module(script,run_name='__main__')

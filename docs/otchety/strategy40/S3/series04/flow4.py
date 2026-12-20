"""Preserve earlier ledgers, register 190–229 after all previous X and Y outcomes."""
from pathlib import Path
from unittest.mock import patch
import csv
import json
import os
import runpy
import sys
import subprocess
import numpy as np
import pin4

HERE = Path(__file__).resolve().parent
THIRD = HERE.parent/'series03'
sys.path.insert(0,str(THIRD))
import after172
from after172 import flow3,yscore,corr,ABC,digest,demand,s,log_entries
sys.path.insert(0,str(HERE))


def freeze(n):
    demand(190<=n<=229 and pin4.check()==n-190,'chronology')
    demand(flow3.pin3.check()==40,'third series')
    last = json.loads((THIRD/'log189.jsonl').read_text().splitlines()[0])
    files = {(THIRD/k).resolve() for k in last['files']}
    for folder in (THIRD,HERE):
        files.update(folder.glob('*.py'))
        files.update(folder.glob('BLOCK*.md'))
        files.update(folder/k for k in ('PLAN.csv','ANALYSIS.md','RESULTS.csv'))
        for row in csv.DictReader((folder/'RESULTS.csv').open()):
            demand(row['plan_sha256']==digest(folder/'PLAN.csv'),'plan')
            for label in ('report','verification'):
                path = folder/row[label]
                demand(row[label+'_sha256']==digest(path),'record')
                files.add(path)
    files.update(THIRD/k for k in ('REVIEW.md','CANDIDATES.csv','DIAGNOSTICS.md',
                                   'log189.jsonl','out189.json'))
    files.update(HERE/f'{label}{n}.md' for label in ('CARD','CRIT','ALLOW'))
    for folder in (HERE.parent,flow3.S2,THIRD):
        demand(digest(folder/'RESULTS.csv') in (folder/'REVIEW.md').read_text(),'prior review')
    for args in (['ls-files','--error-unmatch','--'],['diff','--exit-code','HEAD','--']):
        subprocess.run(['git',*args,*map(str,sorted(files))],cwd=HERE,check=True,stdout=subprocess.DEVNULL)
    return {os.path.relpath(f,HERE):digest(f) for f in sorted(files)}


def prior(index):
    path = s.ROOT/'189'/json.loads((THIRD/'log189.jsonl').read_text().splitlines()[0])['attempt']
    history = after172.previous(189,path,index)
    corr.append(history,index,s.ROOT,189,THIRD,'189')
    trials,universe,repeats = history
    demand(len(trials)==1280 and len(universe)==535 and repeats==6,'pre-190')
    demand(list(universe)[-3:]==['189A','189B','189C'],'189 tail')
    return history


def previous(n,folder,index):
    history = prior(index)
    for i in range(190,n+1):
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
    demand(len(trials)==1280+3*(n-190) and len(universe)==535+3*(n-190),'history size')
    demand(all(v.index.isin(index).all() for v in universe.values()),'prior dates')
    demand(np.isfinite(trials).all() and np.std(trials)>0,'prior dispersion')
    return history


def describe(f,books,result,ledger,number,history):
    step = (number-189)*3
    demand(set(result)==set(ABC),'slots')
    return yscore.describe(f,books,result,history,str(number),3344+step,1280+step,534+step)


old_limits = flow3.limits


def limits(values):
    return dict(old_limits(values),q1=flow3.r.stats70._number(np.min(values)))


if __name__=='__main__':
    script = sys.argv.pop(1)
    demand(script.isidentifier() and any((p/(script+'.py')).is_file() for p in (HERE,THIRD)),'module')
    with patch.object(flow3,'previous',previous),patch.object(flow3,'describe',describe), \
         patch.object(flow3,'freeze',freeze),patch.object(flow3,'limits',limits):
        runpy.run_module(script,run_name='__main__')

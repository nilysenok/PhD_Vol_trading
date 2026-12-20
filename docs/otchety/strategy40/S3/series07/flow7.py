"""Append plan 07 to all earlier observed trials without touching signed sources."""
from pathlib import Path
from unittest.mock import patch
import csv
import json
import os
import subprocess
import sys
import numpy as np
import pin7

HERE = Path(__file__).resolve().parent
SIXTH = HERE.parent/'series06'
sys.path.insert(0,str(SIXTH))
import flow6
from flow6 import flow3,yscore,corr,ABC,digest,demand,s,log_entries,limits
sys.path.insert(0,str(HERE))
import admit7


def freeze(n):
    demand(310<=n<=349 and pin7.check()==n-310,'chronology')
    demand(flow6.pin6.check()==40 and flow6.flow5.pin5.check()==40 and
           flow6.flow5.flow4.pin4.check()==40 and flow3.pin3.check()==40,'prior pins')
    last = json.loads((SIXTH/'log309.jsonl').read_text().splitlines()[0])
    files = {(SIXTH/k).resolve() for k in last['files']}
    for folder in (SIXTH,HERE):
        files.update(folder.glob('*.py'))
        files.update(folder.glob('BLOCK*.md'))
        files.update(folder.glob('TEN*.md'))
        files.update(folder/k for k in ('PLAN.csv','ANALYSIS.md','RESULTS.csv'))
        for row in csv.DictReader((folder/'RESULTS.csv').open()):
            demand(row['plan_sha256']==digest(folder/'PLAN.csv'),'plan')
            for label in ('report','verification'):
                path = folder/row[label]
                demand(row[label+'_sha256']==digest(path),'record')
                files.add(path)
    files.update(SIXTH/k for k in ('REVIEW.md','CANDIDATES.csv','DIAGNOSTICS.md',
                                   'log309.jsonl','out309.json','logHISTORY309_03.jsonl',
                                   'INFORMATION.md','SCIENCE309.md','REACH309.md','SOURCES309.md'))
    files.update(HERE/f'{label}{n}.md' for label in ('CARD','CRIT','ALLOW'))
    files.update(HERE.glob('SCREEN*.md'))
    files.update(HERE.glob('views*.json'))
    files.update([HERE/'GUIDE.md',admit7.CLOCK,admit7.PREDICT])
    for folder in (HERE.parent,flow3.S2,flow6.flow5.flow4.THIRD,flow6.flow5.FOURTH,flow6.FIFTH,SIXTH):
        demand(digest(folder/'RESULTS.csv') in (folder/'REVIEW.md').read_text(),'prior review')
    for args in (['ls-files','--error-unmatch','--'],['diff','--exit-code','HEAD','--']):
        subprocess.run(['git',*args,*map(str,sorted(files))],cwd=HERE,check=True,stdout=subprocess.DEVNULL)
    return {os.path.relpath(f,HERE):digest(f) for f in sorted(files)}


def prior(index):
    path = s.ROOT/'309'/json.loads((SIXTH/'log309.jsonl').read_text().splitlines()[0])['attempt']
    history = flow6.previous(309,path,index)
    corr.append(history,index,s.ROOT,309,SIXTH,'309')
    trials,universe,repeats = history
    demand(len(trials)==1640 and len(universe)==895 and repeats==6,'pre-310')
    demand(list(universe)[-3:]==['309A','309B','309C'],'309 tail')
    return history


def previous(n,folder,index):
    history = prior(index)
    for i in range(310,n+1):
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
    demand(len(trials)==1640+3*(n-310) and len(universe)==895+3*(n-310),'history size')
    demand(all(v.index.isin(index).all() for v in universe.values()),'prior dates')
    demand(np.isfinite(trials).all() and np.std(trials)>0,'prior dispersion')
    return history


def describe(f,books,result,ledger,number,history):
    step = (number-309)*3
    demand(set(result)==set(ABC),'slots')
    yscore.describe(f,books,result,history,str(number),3704+step,1640+step,894+step)
    reserve = admit7.count(number)
    for k in ABC:
        series = s.r.it.port_series(books[k]['main'],f.row,f.m.rate)
        result[k]['extended_dsr'] = s.r.it.dsr(series,history[0],3704+step+history[2]+reserve)


if __name__=='__main__':
    import driver7
    with patch.object(flow3,'previous',previous),patch.object(flow3,'describe',describe), \
         patch.object(flow3,'freeze',freeze),patch.object(flow3,'limits',limits):
        s.main(int(sys.argv[1]),sys.argv[2],driver7.setup)

"""Append plan 08 to all earlier observed trials without touching signed sources."""
from pathlib import Path
from unittest.mock import patch
import csv
import json
import os
import subprocess
import sys
import numpy as np
import pin8

HERE = Path(__file__).resolve().parent
SEVEN = HERE.parent/'series07'
sys.path.insert(0,str(SEVEN))
import flow7
from flow7 import flow6, flow3,yscore,corr,ABC,digest,demand,s,log_entries,limits
sys.path.insert(0,str(HERE))
import admit8


def archived(pins,temporary):
    import retry327
    demand(Path(retry327.__file__)==SEVEN/'retry327.py' and
           digest(SEVEN/'retry327.py')==pins['retry327.py'],'327 verifier')
    paths={temporary/name:h for name,h in retry327.PREFIX.items()}
    demand(len(paths)==3 and set(temporary.iterdir())==set(paths),'327 fixed prefix')
    for path,value in paths.items():
        demand(path.resolve(strict=True)==path and path.is_file() and
               pins[os.path.relpath(path,SEVEN)]==value==digest(path),'327 STOP hash')
    return set(paths)


def freeze(n):
    demand(350<=n<=389 and pin8.check()==n-350,'chronology')
    demand(flow7.pin7.check()==40 and flow6.pin6.check()==40 and flow6.flow5.pin5.check()==40 and
           flow6.flow5.flow4.pin4.check()==40 and flow3.pin3.check()==40,'prior pins')
    last = json.loads((SEVEN/'log349.jsonl').read_text().splitlines()[0])
    files = {(SEVEN/k).resolve() for k in last['files']}
    for folder in (SEVEN,HERE):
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
    files.update(SEVEN/k for k in ('REVIEW.md','log349.jsonl','out349.json','logHISTORY349.jsonl',
        'INFORMATION.md','SCIENCE349.md','REACH349.md','SOURCES349.md','logEP349.jsonl','EPISODES349.md',
        'log324_01_STOP.jsonl','log327_01_STOP.jsonl','GUIDE.md'))
    demand(admit8.old_count()==1417,'prior extended ledger')
    files.update(HERE/f'{label}{n}.md' for label in ('CARD','CRIT','ALLOW'))
    files.update(HERE.glob('SCREEN*.md'))
    files.update(HERE.glob('views*.json'))
    files.add(HERE/'GUIDE.md')
    files.update(admit8.SOURCE/(key+'.py') for key in admit8.PINS)
    for folder in (HERE.parent,flow3.S2,flow6.flow5.flow4.THIRD,flow6.flow5.FOURTH,flow6.FIFTH,flow7.SIXTH,SEVEN):
        demand(digest(folder/'RESULTS.csv') in (folder/'REVIEW.md').read_text(),'prior review')
    files.add(HERE/'PREFLIGHT350.md')
    archive=archived(last['files'],s.ROOT/'327'/'01')
    demand(archive<=files,'327 signed paths')
    for args in (['ls-files','--error-unmatch','--'],['diff','--exit-code','HEAD','--']):
        subprocess.run(['git',*args,*map(str,sorted(files-archive))],cwd=HERE,check=True,stdout=subprocess.DEVNULL)
    return {os.path.relpath(f,HERE):digest(f) for f in sorted(files)}


def prior(index):
    path = s.ROOT/'349'/json.loads((SEVEN/'log349.jsonl').read_text().splitlines()[0])['attempt']
    history = flow7.previous(349,path,index)
    corr.append(history,index,s.ROOT,349,SEVEN,'349')
    trials,universe,repeats = history
    demand(len(trials)==1760 and len(universe)==1015 and repeats==6,'pre-350')
    demand(list(universe)[-3:]==['349A','349B','349C'],'349 tail')
    return history


def previous(n,folder,index):
    history = prior(index)
    for i in range(350,n+1):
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
    demand(len(trials)==1760+3*(n-350) and len(universe)==1015+3*(n-350),'history size')
    demand(all(v.index.isin(index).all() for v in universe.values()),'prior dates')
    demand(np.isfinite(trials).all() and np.std(trials)>0,'prior dispersion')
    return history


def describe(f,books,result,ledger,number,history):
    step = (number-349)*3
    demand(set(result)==set(ABC),'slots')
    yscore.describe(f,books,result,history,str(number),3824+step,1760+step,1014+step)
    reserve = admit8.count(number)
    for k in ABC:
        series = s.r.it.port_series(books[k]['main'],f.row,f.m.rate)
        result[k]['extended_dsr'] = s.r.it.dsr(series,history[0],3824+step+history[2]+reserve)


if __name__=='__main__':
    import driver8
    with patch.object(flow3,'previous',previous),patch.object(flow3,'describe',describe), \
         patch.object(flow3,'freeze',freeze),patch.object(flow3,'limits',limits):
        s.main(int(sys.argv[1]),sys.argv[2],driver8.setup)

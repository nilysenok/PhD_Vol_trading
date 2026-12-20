"""Baseline, prior evidence and fixed search history for S3 rounds 150–189."""
from pathlib import Path
from unittest.mock import patch
import os
import csv
import sys
import json
import subprocess
import numpy as np
import pandas as pd
import pin3

HERE = Path(__file__).resolve().parent
S3 = HERE.parent
S2 = S3/'series02'
X = S2/'corrections'
sys.path.insert(0,str(X))
import s3remedy as corr
import dated148
from series import log_entries,r,ABC,compare
from panel70 import demand,digest
import s3stage as s
import series
sys.path.insert(0,str(HERE))


def freeze(n):
    demand(150<=n<=189 and pin3.check()==n-150,'chronology')
    fixed = corr.freeze(3)
    files = {X/name for name in fixed}
    files.update(X.glob('*.md'))
    files.update(X.glob('*.jsonl'))
    files.update(X.glob('*.json'))
    files.update(HERE.glob('*.py'))
    files.update(HERE.glob('BLOCK*.md'))
    files.update(HERE/k for k in ('PLAN.csv','ANALYSIS.md','RESULTS.csv',f'CARD{n}.md',
                                   f'CRIT{n}.md',f'ALLOW{n}.md'))
    for place in [S3,S2]:
        demand(digest(place/'RESULTS.csv') in (place/'REVIEW.md').read_text(),'prior review')
    for i in (1,2,3):
        notes = [json.loads(v) for v in (X/f'log{i}.jsonl').read_text().splitlines()]
        for k,v in notes[0]['files'].items():
            demand(digest(X/k)==v,k)
        demand('## Влияние поправки' in (X/f'REPORT{i}.md').read_text(),'correction')
        demand(notes[-1]['result'] in (X/f'VERIFY{i}.md').read_text(),'check')
    for row in csv.DictReader((HERE/'RESULTS.csv').open()):
        demand(row['plan_sha256']==digest(HERE/'PLAN.csv'),'plan')
        for label in ('report','verification'):
            path = HERE/row[label]
            demand(row[label+'_sha256']==digest(path),'record')
            files.add(path)
    for args in (['ls-files','--error-unmatch','--'],['diff','--exit-code','HEAD','--']):
        subprocess.run(['git',*args,*map(str,sorted(files))],cwd=HERE,check=True,stdout=subprocess.DEVNULL)
    return {os.path.relpath(f,HERE):digest(f) for f in sorted(files)}


def previous(n,folder,index):
    history = corr.full(index)
    for batch in (1,2,3):
        corr.append(history,index,corr.BASE,batch,X,'X'+str(batch))
    for i in range(150,n+1):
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
    demand(len(trials)==1149+3*(n-150) and len(universe)==404+3*(n-150),'history size')
    demand(all('X'+str(i)+k in universe for i in (1,2,3) for k in ABC),'X history')
    demand(all(v.index.isin(index).all() for v in universe.values()),'prior dates')
    demand(np.isfinite(trials).all() and np.std(trials)>0,'prior dispersion')
    return history


def limits(values):
    return dict(s.limits(values),q2=r.stats70._number(np.partition(values,1)[1]))


def describe(f, books, result, ledger, number, history):
    trials,universe,repeats = history
    trials.extend(result[k]['metrics']['close']['full']['sharpe'] for k in ABC)
    n = 3213+3*(number-149)
    demand(n==2964+3*(number-69)+9 and len(trials)==900+3*(number-69)+9,'search counts')
    ix = f.row
    mate = (f.s4.g_close-f.s4.cost).groupby(f.s4.date).sum().reindex(f.ds[ix]).to_numpy()/17
    for k in ABC:
        w = books[k]['main']
        universe[str(number)+k] = pd.DataFrame(dict(pos=w.P[ix].sum(1)>0,
            net=(w.G-w.C)[ix].mean(1)),index=f.ds[ix].as_unit('ns'))
    for k in ABC:
        record = result[k]
        series = r.it.port_series(books[k]['main'],ix,f.m.rate)
        net = series['net']
        check = compare(universe[str(number)+k],universe)
        demand(check['count']==406+3*(number-150),'U6 comparisons')
        record.update(u6=check, dsr=r.it.dsr(series,trials,n),
                      repeated_dsr=r.it.dsr(series,trials,n+repeats), n_sharpes=len(trials),
                      joint_loss=int(((net<0)&(mate<0)).sum()),
                      rho4=float(np.corrcoef(net,mate)[0,1]), cash_pp=float((series['tot']-net).sum()*100))
        fail = record['fail']
        if check['blocked']:
            fail.append('U6')
        delta = record['controls']['K0']['trading_delta_pp']
        for h in ('h1','h2'):
            cover = record['controls']['K1']['coverage'][h]
            if cover['months']<12 or cover['stocks']<3:
                record['insufficient'].append('K1_coverage_'+h)
            for s in ('entry','exit'):
                if delta[s][h]<=0:
                    fail.append(s+'_'+h)
        record['passes_numeric'] = not (fail or record['insufficient'])



def setup(stack):
    for obj,name,fn in ((series,'previous',previous),(series,'freeze',freeze),
                        (series,'describe',describe),(r.stats70,'_bootstrap_limits',limits)):
        stack.enter_context(patch.object(obj,name,fn))
    dated148.setup(stack)


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)

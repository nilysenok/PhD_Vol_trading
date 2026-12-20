"""Append-only correction batches X1..X3. They do not consume PLAN rows."""
from pathlib import Path
from unittest.mock import patch
import csv
import json
import os
import subprocess
import sys
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
S2 = HERE.parent
sys.path.insert(0,str(S2))
import s3proof
import s3fraction
import s3stage as s
import series
from panel70 import demand,digest
from series import log_entries,projection,r,ABC,compare
sys.path.insert(0,str(HERE))

BASE = s.ROOT/'corrections'


def freeze(n):
    demand(n in (1,2,3),'X batch')
    s3proof.verify()
    files = set(map(Path,r.paths()))
    for root in (S2.parent,S2):
        files.update(root.glob('*.py'))
        files.update(root.glob('*.md'))
        files.update(root.glob('*.csv'))
        files.update(root.glob('*.jsonl'))
        files.update(root.glob('*.json'))
        rows = list(csv.DictReader((root/'RESULTS.csv').open()))
        demand(len(rows)==40,'source plan')
        for row in rows:
            demand(digest(root/'PLAN.csv')==row['plan_sha256'],'plan')
            for k in ('report','verification'):
                demand(digest(root/row[k])==row[k+'_sha256'],'evidence')
    files.update(HERE.glob('*.py'))
    files.update(HERE/f'{stem}{i}.md' for i in range(1,4) for stem in ('CARD','CRIT'))
    files.update([HERE/'CLOCK.md',HERE/f'ALLOW{n}.md'])
    for i in range(1,n):
        files.update(HERE/f'{prefix}{i}.{ext}' for prefix,ext in
                     [('REPORT','md'),('VERIFY','md'),('out','json'),('log','jsonl')])
        demand('## Влияние поправки' in (HERE/f'REPORT{i}.md').read_text(),'prior review')
    for args in (['ls-files','--error-unmatch','--'],['diff','--exit-code','HEAD','--']):
        subprocess.run(['git',*args,*map(str,sorted(files))],cwd=HERE,check=True,stdout=subprocess.DEVNULL)
    return {os.path.relpath(f,HERE):digest(f) for f in sorted(files)}


def append(history,index,root,batch,place,prefix):
    trials,universe,repeats = history
    folder = root/str(batch)
    logs = [json.loads(v) for v in (place/f'log{batch}.jsonl').read_text().splitlines()]
    saved = folder/logs[0]['attempt']
    demand(log_entries(saved)==logs and logs[-1]['event']=='COMPLETE','prior log')
    source = saved/'result.json'
    demand(digest(source)==logs[-1]['result']==digest(place/f'out{batch}.json'),'prior result')
    data = json.loads(source.read_text())['candidates']
    pins = {row['name']:row['output'] for row in logs if row['event']=='PAIR_AGREES'}
    for key in ABC:
        path = saved/(key+'.npz')
        demand(prefix+key not in universe and digest(path)==pins[key],'prior archive')
        trials.append(data[key]['metrics']['close']['full']['sharpe'])
        universe[prefix+key] = projection(path,index)
    return history


def full(index):
    source = s.ROOT/'149'/json.loads((S2/'log149.jsonl').read_text().splitlines()[0])['attempt']
    history = s.previous(149,source,index)
    return append(history,index,s.ROOT,149,S2,'149')


def previous(n,folder,index):
    history = full(index)
    for i in range(1,n+1):
        for run in sorted((BASE/str(i)).iterdir()):
            if run==folder or not run.is_dir():
                continue
            events = log_entries(run)
            if events[-1]['event']=='STOP':
                trials,universe,repeats = history
                history = trials,universe,repeats+sum(row.get('name') in tuple(ABC)
                    for row in events if row['event']=='PAIR_AGREES')
            else:
                demand(i<n and events[-1]['event']=='COMPLETE','prior terminal')
        if i<n:
            append(history,index,BASE,i,HERE,'X'+str(i))
    demand(len(history[0])==1140+3*(n-1) and len(history[1])==395+3*(n-1),'prior observations')
    return history

def describe(f, books, result, ledger, number, history):
    trials,universe,repeats = history
    trials.extend(result[k]['metrics']['close']['full']['sharpe'] for k in ABC)
    n = 3204+3*number
    ix = f.row
    mate = (f.s4.g_close-f.s4.cost).groupby(f.s4.date).sum().reindex(f.ds[ix]).to_numpy()/17
    for k in ABC:
        w = books[k]['main']
        universe['X'+str(number)+k] = pd.DataFrame(dict(pos=w.P[ix].sum(1)>0,
            net=(w.G-w.C)[ix].mean(1)),index=f.ds[ix].as_unit('ns'))
    for k in ABC:
        record = result[k]
        series = r.it.port_series(books[k]['main'],ix,f.m.rate)
        net = series['net']
        check = compare(universe['X'+str(number)+k],universe)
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
    stack.enter_context(patch.object(series,'ROOT',BASE))
    stack.enter_context(patch.object(series,'describe',describe))
    stack.enter_context(patch.object(series,'previous',previous))
    stack.enter_context(patch.object(series,'freeze',freeze))
    stack.enter_context(patch.object(series,'calc',s3fraction.calc))


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)

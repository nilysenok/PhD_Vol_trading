"""One registered S3 triad, START before panel access. Run from S3 with -B."""
import csv
from datetime import datetime, timezone
import importlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

import run70 as r
from panel70 import HERE, DEST, demand, digest, o
from states import expand

ROOT = DEST.parent / 'S3'
ABC = 'ABC'


def freeze(number):
    tracked = r.paths() + [HERE/name for name in (
        'DESIGN.md','PROTOCOL.md','RESULTS.csv','attempt02.jsonl',
        f'CARD{number}.md', f'CRIT{number}.md', f'ALLOW{number}.md')]
    rows = list(csv.DictReader((HERE/'RESULTS.csv').open()))
    demand(len(rows)==number-70 and 71<=number<=109, 'round order')
    for num,row in enumerate(rows,1):
        demand(int(row['round'])==num and row['plan_sha256']==digest(HERE/'PLAN.csv'),'history')
        for label in ('report','verification'):
            path = HERE/row[label]
            demand(digest(path)==row[label+'_sha256'],'historical evidence')
            tracked.append(path)
    for cmd in (['ls-files','--error-unmatch','--'],['diff','--exit-code','HEAD','--']):
        subprocess.run(['git', *cmd, *map(str, tracked)], cwd=HERE, check=True, stdout=subprocess.DEVNULL)
    return {f.name:digest(f) for f in tracked}


def signals(g, number):
    modules = [importlib.import_module(prefix+str(number)) for prefix in ('rules','peer')]
    data = {'K0':g['k'], 'K1':g['k']}
    for j in range(len(o.T)):
        params = [g[key][:,j] for key in ('o','h','l','c')] + [g['end']]
        x,y = (mod.signals(*params) for mod in modules)
        demand(set(x)==set(y) and set(ABC)<=set(x), 'keys')
        for name in x:
            for a,b in zip(x[name],y[name]):
                demand(np.array_equal(a,b), f'{j}/{name} predicates {np.flatnonzero(a!=b)[:3]}')
        first,second = (expand(params[0],params[3],g['k'][:,j],g['end'],z,peer)
                        for z,peer in ((x,False),(y,True)))
        for key in first:
            demand(np.array_equal(first[key],second[key]), f'{j}/{key} states')
            if not j:
                data[key] = np.zeros_like(g['k'])
            data[key][:,j] = first[key]
    return data


def log_entries(folder):
    return [json.loads(line) for line in (folder/'journal.jsonl').read_text().splitlines()]


def projection(archive, index):
    with np.load(archive,allow_pickle=False) as data:
        pos = data['main_P'][-len(index):].sum(1)>0
        net = (data['main_G']-data['main_C'])[-len(index):].mean(1)
    return pd.DataFrame(dict(pos=pos,net=net),index=index)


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
            log = HERE/('attempt02.jsonl' if i==70 else f'log{i}.jsonl')
            demand(digest(log)==digest(path/'journal.jsonl'),'journal')
            demand(entries[-1]['result']==digest(path/'result.json')==digest(HERE/f'out{i}.json'),'result')
            result = json.loads((path/'result.json').read_text())['candidates']
            pins = {row['name']:row['output'] for row in entries if row['event']=='PAIR_AGREES'}
            for key in ABC:
                trials.append(result[key]['metrics']['close']['full']['sharpe'])
                archive = path/(key+'.npz')
                demand(digest(archive)==pins[key], 'U6 history')
                universe[str(i)+key] = projection(archive,u.index)
    demand(len(universe)==155+3*(number-70),'projections')
    return trials,universe,repeats


def compare(x, universe):
    pairs = []
    for label,y in universe.items():
        if y is x:
            continue
        a = x.loc[y.index]
        l, rgt = a.pos.to_numpy(bool), y.pos.to_numpy(bool)
        corr = a.net.corr(y.net) if y.net.std() and a.net.std() else -1
        jaccard = np.sum(l&rgt)/max(1,np.sum(l|rgt))
        pairs.append((label,float(jaccard),float(corr)))
    return dict(count=len(pairs), near=max(pairs,key=lambda v:v[2]),
                blocked=[v for v in pairs if min(v[1:])>=.99])


def describe(f, books, result, ledger, number, history):
    trials,universe,repeats = history
    trials.extend(result[k]['metrics']['close']['full']['sharpe'] for k in ABC)
    n = 2964+3*(number-69)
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
        if number==71:
            if ledger[k]['main']['without_top_5_pp']<=ledger['K0']['main']['without_top_5_pp']:
                fail.append('tail')
            for s in ('close','next'):
                if delta[s]['full']<=0:
                    fail.append(s)
        record['passes_numeric'] = not (fail or record['insufficient'])


def decompose(f,g,x,w):
    prev = np.vstack([np.zeros((1,17)), x['held'][:-1]])
    div = np.log1p(g['div']/np.where(np.isfinite(g['o']),g['o'],1.))*prev/3
    daily = div.reshape(-1,9,17).sum((1,2))
    ps = r.it.port_series(w,f.row,f.m.rate)
    gross = w.G[f.row].mean(1)
    fee = w.C[f.row].mean(1)
    np.testing.assert_allclose(ps['net'],gross-fee,rtol=0,atol=1e-12)
    np.testing.assert_allclose(ps['expo'],w.P[f.row].mean(1),rtol=0,atol=1e-12)
    return dict(payout=daily[f.row],interest=ps['tot']-ps['net'],gross=gross,fee=fee,
                active=w.P[f.row].mean(1)>0)


def calc(folder, emit, number):
    pinned = [json.loads(line) for line in (HERE/'attempt02.jsonl').read_text().splitlines()]
    demand(pinned[1]['past']==[digest(p) for p in r.PAST], 'past changed')
    f = r.load()
    s4 = f.s4.copy(deep=True)
    g = r.grid(f)
    history = previous(number,folder,f.ds[f.row])
    emit('PANEL', control=f.error, dates=len(f.ds), last=str(f.ds[-1].date()),u6=len(history[1]))
    states = signals(g,number)
    emit('SIGNALS_AGREE', count=len(states), grid=list(g['o'].shape))
    books, details = {}, {}
    for k in sorted(states,key=lambda key:(len(key)!=1,key)):
        st = states[k]
        bins = dict(state=st)
        books[k],details[k] = {},{}
        if k in r.stats70.NAMES:
            pos = {t:(st[:,j] & g['right'][:,j])[np.isfinite(g['o'][:,j])].astype(float)
                   for j,t in enumerate(o.T)}
            close,nxt,q = o.evaluate(f.m,pos)
            if k in ('K0','K1'):
                pd.testing.assert_frame_equal(q,f.ref,check_exact=True)
            books[k].update(close=close,next=nxt)
        for scenario, delays in r.DELAYS.items():
            if k not in r.stats70.NAMES and scenario!='main':
                continue
            w,x,d = r.book(f,g,st,k,delays)
            books[k][scenario] = w
            details[k][scenario] = d
            for key,arr in x.items():
                bins[scenario+'_'+key] = arr
            for key in ('P','G','C','E','M'):
                bins[scenario+'_'+key] = getattr(w,key)
            if scenario=='main':
                bins.update(decompose(f,g,x,w))
        path = folder/(k+'.npz')
        np.savez_compressed(path,**bins)
        emit('PAIR_AGREES',name=k,output=digest(path))
    result = r.stats70.summarize(f,books)
    describe(f,books,result,details,number,history)
    demand(f.s4.equals(s4) and digest(DEST/'s4.parquet')==json.loads(
        (HERE/'INPUT70.json').read_text())['local']['s4'], 'S4 changed')
    return dict(candidates=result, ledger=details, s4_unchanged=True, control_error=f.error)


def main(number,attempt):
    demand(__debug__ and attempt.isdigit() and len(attempt)==2,'attempt')
    code = freeze(number)
    folder = ROOT/str(number)/attempt
    folder.mkdir(parents=True,exist_ok=False)
    start = time.monotonic()
    with (folder/'journal.jsonl').open('x') as out:
        def emit(event,**fields):
            entry = dict(utc=datetime.now(timezone.utc).isoformat(),event=event,**fields)
            print(json.dumps(entry,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
            print(event,fields.get('name',''),round(time.monotonic()-start,1),flush=True)
        emit('START',files=code,number=number,attempt=attempt)
        try:
            result = calc(folder,emit,number)
            demand(freeze(number)==code,'changed during execution')
            target = folder/'result.json'
            target.write_text(json.dumps(result,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')
            emit('COMPLETE',result=digest(target))
        except BaseException as exc:
            emit('STOP',message=str(exc),kind=type(exc).__name__)
            raise


if __name__=='__main__':
    main(int(sys.argv[1]),sys.argv[2])

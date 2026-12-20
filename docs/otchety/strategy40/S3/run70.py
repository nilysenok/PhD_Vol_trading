"""One reviewed development experiment. Each retry has a new durable log."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import author70
import peer70
import cash70
import peer_cash70
import stats70
from panel70 import HERE, DEST, demand, digest, load, grid, o, c
import cel_itog_lib as it

NAMES = ('K0','K1','A','B','C','F','D','Axd','Bxd','Cd')
DELAYS = {'main': (1,1), 'entry': (2,1), 'exit': (1,2), 'both': (2,2)}
SOURCE = c.T011.parent
PAST = [SOURCE/'analiz/inputs/registry.csv'] + [
    SOURCE/('t011' if i < 60 else 't012')/f'R{i}/result.json' for i in range(51, 70)]
OUT = DEST.parent / 'evidence70'
PINS = ['CARD01.md','DECISION01.md','PLAN.csv','REVIEW01.md','INTERFACE.md','INPUT70.json','ALLOW70.md']


def paths():
    return [HERE / name for name in PINS] + sorted(HERE.glob('*.py'))


def frozen():
    files = paths()
    for cmd in (['ls-files','--error-unmatch'], ['diff','--exit-code','HEAD','--']):
        subprocess.run(['git', *cmd, *map(str, files)], cwd=HERE, check=True, stdout=subprocess.DEVNULL)
    return {f.name: digest(f) for f in files}


def signals(g):
    results = {'K0': g['k'], 'K1': g['k']}
    for j in range(len(o.T)):
        x = [g[k][:,j] for k in ('o','h','l','c','k')] + [g['end']]
        a = author70.signals(*x)
        b = peer70.signals(*x)
        demand(set(a) == set(b) == set(NAMES[2:]), 'signal keys')
        for k in a:
            same = a[k] == b[k]
            if not same.all():
                raise ValueError(('signal mismatch',k,j,int(np.flatnonzero(~same)[0])))
            results.setdefault(k, np.zeros_like(g['k']))[:,j] = a[k]
    return results


def book(f, g, signal, name, delays):
    args = (g['o'], signal, g['right'], g['month'], *delays, name == 'K0')
    first = author70.execute(*args)
    second = peer70.execute(*args)
    for k in ('fills', 'orders', 'held'):
        demand(np.array_equal(first[k], second[k]), f'order mismatch {name}/{k}/{delays}')
    v = first['held']
    demand(not v[~np.repeat(f.row, 9)].any() and np.array_equal(v, first['fills'].cumsum(0)), 'position')
    demand(not ((first['fills'] > 0) & ~g['right']).any(), 'seat')
    args = (g['o'], g['c'], g['div'], v)
    primary = cash70.account(*args)
    other = peer_cash70.daily(*args[:-1], second['held'])
    err = max(float(np.max(np.abs(primary[k].astype(float) - other[k]))) for k in primary)
    demand(err <= 1e-12 and np.array_equal(primary['M'], f.w.M), f'cash mismatch {name}/{err}')
    wide = o.M.Wide(dates=f.w.dates, Ct=primary['C'], scale=o.S, **primary)
    details = cash70.episodes(g, first)
    demand(abs(details['total_pp'] - 100*(wide.G-wide.C).sum()/17) < 1e-8, 'trade reconciliation')
    return wide, first, dict(details, max_error=err, max_slots=int(v.sum(axis=1).max()))


def overlap(f, books):
    ix = f.row
    u = pd.read_parquet(DEST / 'u6.parquet')
    demand(len(u.columns.levels[0]) == 155 and u.index.as_unit('ns').equals(f.ds[ix].as_unit('ns')), 'U6 dates')
    universe = {k:u[k].dropna() for k in u.columns.levels[0]}
    for k in 'ABC':
        w = books[k]['main']
        universe['70'+k] = pd.DataFrame({'pos':w.P[ix].sum(1)>0,
                                         'net':(w.G-w.C)[ix].mean(1)}, index=u.index)
    out = {}
    for k in 'ABC':
        x = universe['70'+k]
        pairs = []
        for label,y in universe.items():
            if label == '70'+k:
                continue
            a = x.loc[y.index]
            l, r = a.pos.to_numpy(bool), y.pos.to_numpy(bool)
            corr = a.net.corr(y.net) if y.net.std() and a.net.std() else -1
            jaccard = np.sum(l&r)/max(1,np.sum(l|r))
            pairs.append((label,float(jaccard),float(corr)))
        out[k] = dict(count=len(pairs), near=max(pairs,key=lambda v:v[2]),
                      blocked=[v for v in pairs if min(v[1:])>=.99])
    return out


def describe(f, books, result):
    past = pd.read_csv(PAST[0], usecols=['strat','sharpe'])
    trials = list(past.loc[past.strat=='S3','sharpe'].dropna())
    for file in PAST[1:]:
        data = json.loads(file.read_text())
        demand(len(data)==3, file.name)
        trials.extend(v['metrics']['full']['sharpe'] for v in data.values())
    trials.extend(result[k]['metrics']['close']['full']['sharpe'] for k in 'ABC')
    mate = (f.s4.g_close - f.s4.cost).groupby(f.s4.date).sum().reindex(f.ds[f.row]).to_numpy()/17
    checks = overlap(f, books)
    for k in 'ABC':
        w = books[k]['main']
        series = it.port_series(w, f.row, f.m.rate)
        net = series['net']
        result[k].update(u6=checks[k], dsr=it.dsr(series,trials,2967), n_sharpes=len(trials),
                         joint_loss=int(((net < 0)&(mate < 0)).sum()),
                         rho4=float(np.corrcoef(net,mate)[0,1]), cash_pp=float((series['tot']-net).sum()*100))
        if checks[k]['blocked']:
            result[k]['fail'].append('U6')
            result[k]['passes_numeric'] = False


def calc(folder, emit):
    f = load()
    s4 = f.s4.copy(deep=True)
    g = grid(f)
    emit('PANEL', control=f.error, dates=len(f.ds), past=[digest(x) for x in PAST])
    states = signals(g)
    emit('SIGNALS_AGREE', count=len(states), grid=list(g['o'].shape))
    books, details = {}, {}
    for k in NAMES:
        st = states[k]
        pos = {t:(st[:,j] & g['right'][:,j])[np.isfinite(g['o'][:,j])].astype(float)
               for j,t in enumerate(o.T)}
        close,nxt,q = o.evaluate(f.m,pos)
        if k in ('K0','K1'):
            pd.testing.assert_frame_equal(q, f.ref, check_exact=True)
        books[k], details[k] = dict(close=close,next=nxt), {}
        bins = dict(state=st)
        for scenario, delays in DELAYS.items():
            if k not in stats70.NAMES and scenario != 'main':
                continue
            w, x, r = book(f,g,st,k,delays)
            books[k][scenario] = w
            details[k][scenario] = r
            for key, arr in x.items():
                bins[scenario+'_'+key] = arr
            for key in ('P','G','C','E','M'):
                bins[scenario+'_'+key] = getattr(w,key)
        file = folder / (k+'.npz')
        np.savez_compressed(file, **bins)
        emit('PAIR_AGREES', name=k, output=digest(file))
    result = stats70.summarize(f, books)
    describe(f, books, result)
    demand(f.s4.equals(s4), 'S4 changed')
    return dict(candidates=result, ledger=details, s4_unchanged=True, control_error=f.error)


def main(attempt):
    demand(__debug__ and attempt.isdigit() and len(attempt)==2, 'attempt must be two digits')
    code = frozen()
    folder = OUT / attempt
    folder.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    with (folder/'journal.jsonl').open('x') as out:
        def emit(event, **fields):
            entry = dict(utc=datetime.now(timezone.utc).isoformat(), event=event, **fields)
            print(json.dumps(entry, allow_nan=False), file=out, flush=True)
            os.fsync(out.fileno())
            print(event,fields.get('name',''),round(time.monotonic()-start,1),flush=True)
        emit('START', files=code, attempt=attempt)
        try:
            result = calc(folder, emit)
            demand(frozen()==code, 'changed during execution')
            target = folder/'result.json'
            target.write_text(json.dumps(result, indent=2, allow_nan=False,
                                          default=lambda x:x.item())+'\n')
            emit('COMPLETE', result=digest(target))
        except BaseException as exc:
            emit('STOP', message=str(exc), kind=type(exc).__name__)
            raise


if __name__ == '__main__':
    main(sys.argv[1])

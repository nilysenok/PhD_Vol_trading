"""Saved development books only. Recompute the portfolio Sharpe, U6 and DSR diagnostics."""
import csv
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO, StringIO
import json
import math
import os
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

HERE = Path(__file__).resolve().parent
S3 = HERE / 'S3'
RUN = HERE.parents[2] / 'data/run/strategy40'
OLD = HERE.parents[3] / 'PhD_Vol_trading_gl3v_trend/docs/plany/trend'
FIRST = '2e1d1607b6246969f2dac333eaac32a6837b0c9da854a187b16cdf1ae702e5ad'
PAYOUT = {1:('108A','108B','108C'), 2:('134A','134B','134C'),
          3:('135A','136C','147C'), 4:('138A','139A')}


def need(condition, label):
    if not condition:
        raise ValueError(label)


def signed(path, pin):
    need(path.resolve(strict=True) == path and path.is_file(), path)
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == pin, path)
    return raw


def past(pins):
    paths = [OLD/'analiz/inputs/registry.csv'] + [
        OLD/('t011' if i < 60 else 't012')/f'R{i}/result.json' for i in range(51, 70)]
    need(len(pins) == len(paths), 'old pins')
    records = csv.DictReader(StringIO(signed(paths[0], pins[0]).decode('utf-8-sig')))
    values = [float(r['sharpe']) for r in records if r['strat'] == 'S3' and
              r['sharpe'].strip().lower() not in ('', 'nan')]
    for file, pin in zip(paths[1:], pins[1:]):
        old = json.loads(signed(file, pin))
        need(len(old) == 3, file)
        values.extend(r['metrics']['full']['sharpe'] for r in old.values())
    need(len(values) == 900 and np.isfinite(values).all(), 'trial panel')
    return values


def inputs():
    source = json.loads(signed(S3/'INPUT70.json', FIRST))
    need(source['last'] == '2021-12-30', 'boundary')
    def panel(key):
        buf = signed(RUN/'s3-70'/(key+'.parquet'), source['local'][key])
        return pd.read_parquet(BytesIO(buf))

    cache = panel('u6')
    index = cache.index
    need(index.is_monotonic_increasing and index.is_unique and cache.shape == (1765, 310)
         and index[0] == pd.Timestamp('2015-01-05') and index[-1] == pd.Timestamp('2021-12-30'), 'dates')
    rate = panel('rate').value
    need(rate.index.max() <= index[-1] and rate.index.is_unique, 'rate')
    universe = {}
    for key in cache.columns.levels[0]:
        valid = cache[key][['pos','net']].notna().all(axis=1).to_numpy()
        part = cache[key].iloc[valid]
        universe[key] = (valid, part.pos.to_numpy(bool), part.net.to_numpy(float))
    need(len(universe) == 155, 'U6 dimensions')
    return index, rate, universe


def portfolio(net, exposure, dates, rate):
    interest = rate.reindex(dates).ffill().bfill().to_numpy(float)
    days = np.r_[1, np.diff(dates.to_numpy(dtype='datetime64[D]')).astype(int)]
    need(np.isfinite(interest).all() and (days >= 1).all(), 'rate or calendar')
    need(min(exposure) >= 0 and max(exposure) <= 1+1e-12, 'gross exposure')
    accrual = days * interest / 365
    excess = net - exposure * accrual
    total = excess + accrual
    mu = math.fsum(excess) / len(net)
    center = math.fsum(total) / len(net)
    vol = math.sqrt(math.fsum((total-center)**2) / (len(net)-1))
    return (mu*math.sqrt(252)/vol if vol > 1e-12 else 0.), excess


def cash_metrics(position, pnl, observed, years):
    """Rebuild the five other metrics from cash already net of the actual fees."""
    need(position.shape==pnl.shape==observed.shape and observed.dtype.kind=='b', 'panel')
    need(position.shape[1]==17 and years>0, 'scale')
    def drawdown(series):
        equity = np.cumsum(series)
        return (np.maximum.accumulate(equity)-equity).max()*100
    measures = []
    for j in range(17):
        valid = observed[:,j]
        if valid.sum()<30:
            continue
        x = pnl[valid,j]
        weights = np.abs(position[valid,j])
        active = weights>0
        wr = np.count_nonzero(x[active]>0)/active.sum() if active.any() else 0.
        measures.append((round(math.fsum(x)*100/years,2),
                         -np.round(drawdown(x/(17/3)),2),
                         np.round(wr*100,1),np.round(np.mean(weights)*100,1)))
    need(bool(measures),'no eligible instruments')
    answer = dict(zip(('ret','dd','wr','expo'),np.mean(measures,axis=0)))
    answer['dd_port'] = -round(float(drawdown(pnl.sum(axis=1)/17)),2)
    return answer


def deflate(sr, excess, trials, count):
    mean = math.fsum(trials)/len(trials)
    var = math.fsum((x-mean)**2 for x in trials)/(len(trials)-1)
    centered = excess - math.fsum(excess)/len(excess)
    standardized = centered / math.sqrt(math.fsum(centered**2)/len(excess))
    skew = math.fsum(standardized**3)/len(excess)
    kurt = math.fsum(standardized**4)/len(excess)
    q = -ndtri(1/count)
    correction = -ndtri(1/(math.e*count))
    benchmark = math.sqrt(var)*(q+np.euler_gamma*(correction-q))
    denom = 252 - skew*sr*math.sqrt(252) + (kurt-1)*sr**2/4
    dsr = ndtr((sr-benchmark)*math.sqrt((len(excess)-1)/denom))
    return dict(sharpe=sr, T=len(excess), skew=skew, kurt=kurt, N=count, var=var, sr0=benchmark, dsr=dsr)


def similarity(key, universe):
    _, pos, net = universe[key]
    scores = []
    for label, (valid, held, pnl) in universe.items():
        if label == key:
            continue
        x = pos[valid]
        union = np.count_nonzero(x | held)
        overlap = np.count_nonzero(x & held)/max(1, union)
        left = net[valid]-net[valid].mean()
        right = pnl-pnl.mean()
        scale = np.sqrt((left**2).sum()*(right**2).sum())
        correlation = float((left*right).sum()/scale) if scale else -1.
        scores.append((label, overlap, correlation))
    return scores


def nearest(key,universe,pairs,reference,emit):
    """Keep the original order at a machine-precision tie, checking both calculations."""
    near = max(pairs,key=lambda a:a[2])
    if near[0]==reference[0]:
        return near
    valid,_,net = universe[key]
    need(valid.all(),'partial candidate')
    matches = []
    for label,overlap,rho in pairs:
        subset,_,other = universe[label]
        x,y = pd.Series(net[subset]),pd.Series(other)
        reported = float(x.corr(y)) if x.std() and y.std() else -1.
        need(abs(reported-rho)<=2e-12,(key,label,'independent correlation'))
        matches.append((label,overlap,reported))
    restored = max(matches,key=lambda a:a[2])
    chosen, = [v for v in pairs if v[0]==reference[0]]
    emit('NEAREST',key=key,independent=near,original=reference,reconstructed=restored,
         gap=near[2]-chosen[2],compared=len(matches))
    need(list(restored)==list(reference) and near[2]-chosen[2]<=2e-15,
         (key,near,restored,reference))
    need([v[0] for v in matches if min(v[1:])>=.99]==
         [v[0] for v in pairs if min(v[1:])>=.99],'different U6 decisions')
    return chosen


def source_folder(n):
    need(n>=70, 'round before the new S3 plans')
    number = 1+(n-70)//40
    folder = S3 if number==1 else S3/f'series{number:02d}'
    need(folder.resolve()==folder and (folder/'PLAN.csv').is_file(),'unregistered S3 plan')
    return folder


def saved(n, correction=False):
    if correction=='Y':
        from audit_paycheck173 import LOG
        need(n in PAYOUT,'unknown payout correction')
        evidence = source_folder(172)/'payments'
        original = '../../INPUT70.json'
        base = RUN/'S3/payments'/str(n)
    elif correction:
        need(n in (1,2,3),'unknown clock correction')
        evidence = source_folder(149)/'corrections'
        original = '../../INPUT70.json'
        base = RUN/'S3/corrections'/str(n)
    else:
        evidence = source_folder(n)
        original = 'INPUT70.json' if evidence==S3 else '../INPUT70.json'
        base = RUN/'evidence70' if n == 70 else RUN/'S3'/str(n)
    attempts, repeats = [], 0
    for folder in sorted(base.iterdir()):
        if not folder.is_dir():
            continue
        rows = (folder/'journal.jsonl').read_bytes()
        log = list(map(json.loads, rows.splitlines()))
        need(log[0]['event'] == 'START' and log[0]['files'][original] == FIRST, 'START')
        if correction:
            need(log[0]['number']==n and log[0]['attempt']==folder.name,'correction attempt')
        if correction=='Y':
            need(log[0]['files']['../logPAY173.jsonl']==LOG,'payout evidence')
        stage = log[-1]['event']
        need(stage in ('STOP','COMPLETE'), 'unfinished attempt')
        name = f'attempt{folder.name}' if n == 70 else ('log' if stage == 'COMPLETE' else 'stop')+str(n)
        need((evidence/(name+'.jsonl')).read_bytes() == rows, name)
        if stage == 'STOP':
            repeats += sum(r.get('name') in ('A','B','C') for r in log if r['event']=='PAIR_AGREES')
        else:
            attempts.append((folder, log))
    (folder, log), = attempts
    pin = log[-1]['result']
    raw = signed(folder/'result.json', pin)
    need(raw == signed(evidence/f'out{n}.json', pin), n)
    files = {r['name']: r['output'] for r in log if r['event']=='PAIR_AGREES'}
    return folder, json.loads(raw)['candidates'], files, repeats, log[1]


def matrices_for(data,scenario,length):
    matrices = [data[scenario+'_'+k][-length:] for k in ('P','G','C')]
    need(all(a.shape==(length,17) and np.isfinite(a).all() for a in matrices),'matrix')
    return matrices


def relative(candidate,control,dates,values):
    """Rebuild control differences, including zero-return months and changed exposure."""
    scenarios = ('main','entry','exit','both')
    errors = []
    def equal(x,y):
        error = abs(float(x)-y)
        need(math.isfinite(error) and error<=1e-10,(x,y))
        errors.append(error)
    year = dates.year.to_numpy()
    months = (year-2015)*12+dates.month.to_numpy()-1
    windows = dict(full=np.ones(len(dates),bool),h1=year<2019,h2=year>=2019)
    contrasts = {}
    for s in scenarios:
        p,g,c = candidate[s]
        rp,rg,rc = control[s]
        for fees in ((1,2) if s in ('main','both') else (1,)):
            name = s if fees==1 else s+'_double_fee'
            delta = ((g-fees*c)-(rg-fees*rc)).sum(axis=1)
            contrasts[name] = {}
            for h,mask in windows.items():
                effect = math.fsum(delta[mask])*100/17
                equal(effect,values['trading_delta_pp'][name][h])
                contrasts[name][h] = effect
    p,g,c = candidate['main']
    rp,rg,rc = control['main']
    net,ref = g-c,rg-rc
    diff = net-ref
    changed = np.maximum.reduce([abs(p-rp),abs(diff),abs(c-rc)])>1e-12
    equal(changed.sum(),values['changed_cells'])
    result = {}
    for h,begin,end in [('h1',0,48),('h2',48,84)]:
        selection = windows[h]
        overlap = values['coverage'][h]
        affected = set(months[selection & changed.any(axis=1)])
        equal(len(affected),overlap['months'])
        equal(changed[selection].any(axis=0).sum(),overlap['stocks'])
        need(len(overlap['series'])==end-begin and
             overlap['affected']==[i in affected for i in range(begin,end)],'calendar coverage')
        for i,amount in enumerate(overlap['series'],begin):
            equal(diff[months==i].sum()*100/17,amount)
        exposure = values['equal_exposure'][h]
        a,b = (x[selection].sum()/17 for x in (p,rp))
        equal(a,exposure['candidate'])
        equal(b,exposure['control'])
        adjusted = None
        if min(a,b)>0:
            adjusted = float((net[selection].sum()/a-ref[selection].sum()/b)*min(a,b)*100/17)
            equal(adjusted,exposure['delta_pp'])
        else:
            need(exposure['delta_pp'] is None,'empty control')
        result[h] = dict(months=len(affected),stocks=overlap['stocks'],adjusted=adjusted,
                         **{s:parts[h] for s,parts in contrasts.items()})
    for y in range(2015,2022):
        equal(diff[year!=y].sum()*100/17,values['omit_year_pp'][str(y)])
    names = 'AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
    need(set(names)==set(values['omit_ticker_pp']),'ticker list')
    for i,k in enumerate(names):
        equal((diff.sum()-diff[:,i].sum())*100/17,values['omit_ticker_pp'][k])
    return dict(result,checks=len(errors),error=max(errors))


def correction_delta(batch,tag,book,summary,dates,emit,kind='X'):
    """Keep the original in the search family, compare each changed leg independently."""
    from check import TARGETS
    names=PAYOUT if kind=='Y' else {
        1:('137B','142B','142C'),2:('144A','144B','144C'),3:('145B','146C','149B')}
    original=names[batch]['ABC'.index(tag)]
    source,previous,pins,_,_=saved(int(original[:-1]))
    old=original[-1]
    key=kind+str(batch)+tag
    if kind=='Y':
        from audit_paycheck173 import BASE, LOG
        rows=map(json.loads,signed(BASE/'logPAY173.jsonl',LOG).splitlines())
        predicted={r['scenario']:r['changes'] for r in rows if r.get('rule')==original}
        need(set(predicted)=={'main','entry','exit','both'},'missing payout scenario')
    def indicators(row):
        x=row['metrics']['main']['full']
        numbers=[x[name] for name in ('sharpe','ret','dd','wr')]
        return [v>=goal for v,goal in zip(numbers,TARGETS['S3'])]
    cases={}
    with np.load(BytesIO(signed(source/(old+'.npz'),pins[old])),allow_pickle=False) as prior:
        for scenario in ('main','entry','exit','both'):
            def differences(field):
                name=scenario+'_'+field
                p,q=prior[name],book[name]
                need(p.shape==q.shape and p.dtype==q.dtype,'scenario layouts')
                return int(np.count_nonzero(p!=q))
            _,a,b=matrices_for(prior,scenario,len(dates))
            _,c,d=matrices_for(book,scenario,len(dates))
            delta=((c-d)-(a-b))*100/17
            actual=math.fsum(delta.flat)
            def relative_sum(row):
                return row['controls']['K0']['trading_delta_pp'][scenario]['full']
            need(abs(actual-(relative_sum(summary)-relative_sum(previous[old])))<1e-10,'delta identity')
            changes=dict(orders=differences('orders'),fills=differences('fills'))
            if kind=='Y':
                changes['held']=differences('held')
                if batch in (2,3):
                    changes['weight']=differences('weight')
                need(changes==predicted[scenario],(key,scenario,changes,predicted[scenario]))
            else:
                changes['weights']=differences('weight')
            cases[scenario]=dict(changes,net=actual,absolute=math.fsum(abs(delta).flat))
    emit('PAYOUT' if kind=='Y' else 'CLOCK',key=key,original=original,
         prior=indicators(previous[old]),current=indicators(summary),
         passed=summary['passes_numeric'],coverage=not summary['insufficient'],results=cases)


def sequence(stop, corrections, payouts=0):
    for n in range(70,stop+1):
        yield n, False
        if n==149:
            for batch in range(1,corrections+1):
                yield batch, True
        if n==172:
            for batch in range(1,payouts+1):
                yield batch, 'Y'


def audit(stop, emit, corrections=0, payouts=0):
    dates, rate, universe = inputs()
    windows = {'full': np.ones(len(dates), bool), 'h1': dates.year<2019, 'h2': dates.year>=2019}
    trials, repeats, added = [], 0, 0
    for n,fix in sequence(stop,corrections,payouts):
        folder, records, hashes, extra, panel = saved(n,fix)
        kind = 'Y' if fix=='Y' else 'X' if fix else ''
        prefix = kind+str(n)
        tags = 'ABC'[:len(PAYOUT[n])] if fix=='Y' else 'ABC'
        if fix=='Y':
            need(panel['event']=='PANEL' and panel['control']==0 and panel['last']=='2021-12-30'
                 and (panel['paid'],panel['known'],panel['u6'])==(171,145,len(universe)),
                 'payout panel')
            need(set(records)==set(tags),'payout candidates')
        added += len(tags)
        if fix:
            emit('CORRECTION',batch=prefix,books=hashes,calls=0)
        if n == 70:
            trials = past(panel['past'])
        repeats += extra
        scores = {}
        controls = {}
        for name in ('K0','K1'):
            with np.load(BytesIO(signed(folder/(name+'.npz'),hashes[name])), allow_pickle=False) as data:
                controls[name] = {s:matrices_for(data,s,len(dates)) for s in ('main','entry','exit','both')}
        for tag in tags:
            r = records[tag]
            trials.append(r['metrics']['close']['full']['sharpe'])
            key = prefix+tag
            need(key not in universe,'duplicate trial label')
            buf = signed(folder/(tag+'.npz'), hashes[tag])
            with np.load(BytesIO(buf), allow_pickle=False) as data:
                if fix:
                    correction_delta(n,tag,data,r,dates,emit,kind)
                scenarios = {}
                for s in ('main', 'entry', 'exit', 'both'):
                    matrices = scenarios[s] = matrices_for(data,s,len(dates))
                    p, g, c = matrices
                    observed = data[s+'_M'][-len(dates):]
                    net = (g-c).sum(axis=1)/17
                    expo = np.abs(p).sum(axis=1)/17
                    for part, mask in windows.items():
                        sr, ex = portfolio(net[mask], expo[mask], dates[mask], rate)
                        need(round(sr,3) == r['metrics'][s][part]['sharpe'], (key,s,part,sr))
                        actual = cash_metrics(p[mask],(g-c)[mask],observed[mask],
                                              dict(full=7,h1=4,h2=3)[part])
                        for k,value in actual.items():
                            ref = r['metrics'][s][part][k]
                            need(abs(value-ref)<1e-10,(key,s,part,k,float(value),ref))
                        if s == 'main' and part == 'full':
                            scores[key] = sr, ex
                            universe[key] = mask, expo>0, net
                for name,control in controls.items():
                    summary = relative(scenarios,control,dates,r['controls'][name])
                    emit('CONTROL',key=key,control=name,**summary)
        for key, (sr, ex) in scores.items():
            r = records[key[-1]]
            need(len(trials) == r['n_sharpes'], 'history size')
            count = 2964+added
            need(len(trials)==900+added and len(universe)==155+added,'trial history')
            err = 0.
            for field, t in [('dsr', count), ('repeated_dsr', count+repeats)]:
                if n == 70 and field == 'repeated_dsr':
                    continue
                expected = deflate(sr,ex,trials,t)
                need(set(expected) == set(r[field]), field)
                err = max(err, max(abs(value-r[field][k]) for k,value in expected.items()))
            pairs = similarity(key, universe)
            blocked = [a for a in pairs if min(a[1:])>=.99]
            ref = r['u6']
            near = nearest(key,universe,pairs,ref['near'],emit)
            need(len(pairs) == ref['count'] and len(blocked) == len(ref['blocked']), key)
            for x,y in zip([near]+blocked,[ref['near']]+ref['blocked']):
                need(x[0] == y[0], key)
                err = max(err, abs(x[1]-y[1]), abs(x[2]-y[2]))
            need(err <= 2e-12, (key, err))
            emit('VERIFIED', key=key, comparisons=len(pairs), sharpe_checks=12, cash_checks=60, error=err,
                 duplicates=len(blocked), trial_values=len(trials), count=count, repeats=repeats,
                 dsr=r['dsr']['dsr'], correlation=near[2])


def run(stop, name, corrections=None, payouts=None):
    if corrections is None:
        corrections=3 if stop>=150 else 0
    need((stop==149 and 0<=corrections<=3) or
         (stop<149 and corrections==0) or (stop>=150 and corrections==3),'correction scope')
    if payouts is None:
        payouts=4 if stop>=173 else 0
    need((stop==172 and 0<=payouts<=4) or (stop<172 and payouts==0)
         or (stop>=173 and payouts==4),'payout scope')
    source_folder(stop)
    need(re.fullmatch(rf'trend{stop}_[0-9]{{2}}\.jsonl', name), 'scope')
    if stop>=110:
        from check import review, plan
        seen = set()
        for first in range(70,stop-39,40):
            review(source_folder(first),seen)
        plan(source_folder(stop))
    with (HERE/name).open('x') as out:
        def emit(event, **details):
            row = dict(event=event, utc=datetime.now(timezone.utc).isoformat(), **details)
            print(json.dumps(row, allow_nan=False, sort_keys=True), file=out, flush=True)
            os.fsync(out.fileno())
        emit('START',last=stop,corrections=corrections,payouts=payouts,calls=0,
             code=sha256(Path(__file__).read_bytes()).hexdigest())
        try:
            audit(stop, emit, corrections, payouts)
        except BaseException as error:
            emit('ERROR', error=str(error)[:250])
            raise
        emit('PASS', calls=0)


if __name__ == '__main__':
    need(3<=len(sys.argv)<=5,'last_round filename [clock_corrections [payout_corrections]]')
    run(int(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:]))

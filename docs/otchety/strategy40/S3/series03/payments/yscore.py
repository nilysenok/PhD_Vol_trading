"""Accounting for actual Y candidates, including the final pair without a filler trial."""
from unittest.mock import patch
from ybase import (CANDIDATES,BASE,HERE,demand,digest,r,series,pd,np,json,flow3,s)
import stats70 as stats


def size(n):
    return sum(map(len,CANDIDATES[:n+1]))


def archive(history,index,n):
    trials,universe,repeats = history
    events = list(map(json.loads,(HERE/f'log{n}.jsonl').read_text().splitlines()))
    path = BASE/str(n)/events[0]['attempt']
    demand(events==series.log_entries(path) and events[-1]['event']=='COMPLETE','log Y')
    demand(events[-1]['result']==digest(path/'result.json')==digest(HERE/f'out{n}.json'),'Y result')
    data = json.loads((path/'result.json').read_text())['candidates']
    demand(set(data)==set(CANDIDATES[n]),'Y candidates')
    hashes = {v['name']:v['output'] for v in events if v['event']=='PAIR_AGREES'}
    for k in CANDIDATES[n]:
        name = f'Y{n}{k}'
        book = path/(k+'.npz')
        demand(name not in universe and digest(book)==hashes[k],'Y book')
        trials.append(data[k]['metrics']['close']['full']['sharpe'])
        universe[name] = series.projection(book,index)
    return history


def add_y(history,index,n,folder=None):
    for group in range(n+1):
        for run in sorted((BASE/str(group)).iterdir()):
            if run==folder or not run.is_dir():
                continue
            events = series.log_entries(run)
            if events[-1]['event']=='STOP':
                trials,universe,repeats = history
                repeats += sum(v['event']=='PAIR_AGREES' and v['name'] in tuple(CANDIDATES[group])
                               for v in events)
                history = trials,universe,repeats
            else:
                demand((group<n or folder is None) and events[-1]['event']=='COMPLETE','prior Y')
        if group<n or folder is None:
            archive(history,index,group)
    return history


def previous(n,folder,index):
    source = s.ROOT/'172'/json.loads((flow3.HERE/'log172.jsonl').read_text().splitlines()[0])['attempt']
    history = flow3.previous(172,source,index)
    flow3.corr.append(history,index,s.ROOT,172,flow3.HERE,'172')
    trials,universe,repeats = add_y(history,index,n,folder)
    demand(len(trials)==1218+size(n-1) and len(universe)==473+size(n-1),'prior observations')
    demand(all(v.index.isin(index).all() for v in universe.values()),'prior dates')
    return trials,universe,repeats


def numerical(f,books,keys,quantity):
    names = tuple(keys)+('K0','K1')
    with patch.object(stats,'NAMES',names):
        stats._validate(f,books)
    windows = stats._windows(f)
    extended = {k:{**{z:books[k][z] for z in stats.SCENARIOS},
                   **{z+'_double_fee':stats._double_fee(books[k][z]) for z in ('main','both')}}
                for k in names}
    scores = {k:stats._scores(v,f.m.rate,windows) for k,v in extended.items()}
    result = {}
    for k in keys:
        controls = {ref:stats._comparison(f,extended[k],extended[ref],scores[k],scores[ref],windows)
                    for ref in ('K0','K1')}
        with patch.object(stats,'_bootstrap_limits',flow3.limits):
            boot = stats._bootstrap(controls['K0']['coverage'])
        fail,missing,peaks = stats._decisions(scores[k],controls,boot,extended[k],f.row)
        rec = dict(metrics=scores[k],controls=controls,bootstrap=boot,daily_capital_peak=peaks,
                   fail=fail,insufficient=missing)
        if quantity and np.array_equal(books[k]['main'].P>0,books['K1']['main'].P>0):
            rec['quantity_delta'] = {}
            for h in stats.HALVES:
                fail.remove('K1_added_less_removed_'+h)
                value = controls['K1']['trading_delta_pp']['main'][h]
                rec['quantity_delta'][h] = value
                if value<=0:
                    fail.append('K1_size_'+h)
        rec['passes_numeric'] = not (fail or missing)
        result[k] = rec
    return result


def describe(f,books,result,history,prefix,count,observations,comparisons):
    trials,universe,repeats = history
    ix = f.row
    mate = (f.s4.g_close-f.s4.cost).groupby(f.s4.date).sum().reindex(f.ds[ix]).to_numpy()/17
    for k,rec in result.items():
        name = prefix+k
        demand(name not in universe,'existing trial')
        trials.append(rec['metrics']['close']['full']['sharpe'])
        w = books[k]['main']
        universe[name] = pd.DataFrame(dict(pos=w.P[ix].sum(1)>0,net=(w.G-w.C)[ix].mean(1)),
                                     index=f.ds[ix].as_unit('ns'))
    demand(len(trials)==observations and np.isfinite(trials).all(),'dispersion')
    for k,rec in result.items():
        portfolio = r.it.port_series(books[k]['main'],ix,f.m.rate)
        check = series.compare(universe[prefix+k],universe)
        demand(check['count']==comparisons,'U6 comparisons')
        net = portfolio['net']
        rec.update(u6=check,dsr=r.it.dsr(portfolio,trials,count),
                   repeated_dsr=r.it.dsr(portfolio,trials,count+repeats),n_sharpes=len(trials),
                   joint_loss=int(((net<0)&(mate<0)).sum()),rho4=float(np.corrcoef(net,mate)[0,1]),
                   cash_pp=float((portfolio['tot']-net).sum()*100))
        if check['blocked']:
            rec['fail'].append('U6')
        for h in stats.HALVES:
            cover = rec['controls']['K1']['coverage'][h]
            if cover['months']<12 or cover['stocks']<3:
                rec['insufficient'].append('K1_coverage_'+h)
            for tag in ('entry','exit'):
                if rec['controls']['K0']['trading_delta_pp'][tag][h]<=0:
                    rec['fail'].append(tag+'_'+h)
        rec['passes_numeric'] = not (rec['fail'] or rec['insufficient'])
    return result


def score(n,f,books,history):
    result = numerical(f,books,CANDIDATES[n],n in (2,3))
    return describe(f,books,result,history,'Y'+str(n),3282+size(n),1218+size(n),472+size(n))

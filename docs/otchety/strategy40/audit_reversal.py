"""Cross-round checks for the S2 development series from stored executions only."""
import csv
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
S2 = HERE/'S2'
DATA = HERE.parents[2]/'data/run/strategy40/S2'


def require(ok, label):
    if not ok:
        raise ValueError(label)


def signed(path, pin):
    require(path.is_file() and path.resolve() == path, path)
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, path)
    return raw


def trace(row, journal):
    evidence = signed(S2/row['verification'], row['verification_sha256']).decode()
    signed(S2/row['report'], row['report_sha256'])
    signed(S2/'PLAN.csv', row['plan_sha256'])
    pair = {}
    for name in ('summary.json','audit.json'):
        end, = [j for j in journal if j['state']=='COMPLETE' and name in j['output']
                and j['id']+'/'+name+' `'+j['output'][name]+'`' in evidence]
        start, = [j for j in journal if j['id']==end['id'] and j['state']=='START']
        require(start['code']['PLAN.csv'] == row['plan_sha256'] and start['utc'] <= end['utc'], name)
        require(re.fullmatch('[a-z0-9_]+', end['id']), 'path')
        folder = DATA/end['id']
        pair[name] = (folder, end['output'])
        signed(folder/name, end['output'][name])
    folder, digests = pair['audit.json']
    proof = json.loads(signed(folder/'audit.json', digests['audit.json']))
    source, inputs = pair['summary.json']
    require(proof['source'] == source.name and proof['summary'] == inputs['summary.json'], 'audit source')
    return pair['summary.json']


def ledger(book, size):
    """Split settled trades over marked dates, including zero-return active days."""
    day, stock = book['day'].astype(int), book['j'].astype(int)
    key = day*17 + stock
    require(len(np.unique(key)) == len(book) and (day >= 0).all() and (day < size).all()
            and (stock >= 0).all() and (stock < 17).all(), 'duplicate or invalid execution')
    require(book['net'].dtype.kind == 'i' and (book['q'] >= 0).all(), 'cents')
    require((book['net'][book['q']==0]==0).all(), 'inactive balance')
    net = np.zeros((size,17), np.int64)
    active = np.zeros_like(net, dtype=bool)
    net[day,stock] = book['net']
    active[day,stock] = book['q'] > 0
    if 'sell' in book.dtype.names:
        held = book['sell'] >= 54
        if 'next_net' not in book.dtype.names:
            require(not held.any(), 'missing overnight leg')
        else:
            delta = book['next_net']
            require(delta.dtype.kind == 'i' and (delta[~held]==0).all(), 'unmatched overnight leg')
            d, j = day[held], stock[held]
            require((d+1 < size).all() and active[d,j].all() and not active[d+1,j].any(),
                    'invalid overnight interval')
            net[d,j] -= delta[held]
            net[d+1,j] += delta[held]
            active[d+1,j] = True
    require(net.sum() == book['net'].sum(), 'settlement')
    return net, active


def rollup(book, calendar):
    net, active = ledger(book,len(calendar))
    daily = net.sum(axis=1)
    first = calendar < np.datetime64('2019-01-01')
    yr = calendar.astype('datetime64[Y]').astype(int)+1970
    count = active.sum(axis=0)
    cumulative = net.cumsum(axis=0)
    dd = (np.maximum.accumulate(cumulative,axis=0)-cumulative).max(axis=0)
    from_zero = np.maximum(dd, -cumulative.min(axis=0))
    scale = 10_000_000
    years = int((calendar[-1]-calendar[0])/np.timedelta64(1,'D')+1)/365.25
    return dict(cents=int(daily.sum()), carry=int(active.sum()-(book['q']>0).sum()),
                first=int(daily[first].sum()), second=int(daily[~first].sum()),
                no2020=int(daily[yr!=2020].sum()), no_top3=int(np.sort(daily)[:-3].sum()),
                positive_pct=float(np.mean((net>0).sum(axis=0)/np.maximum(1,count))*100),
                portfolio_dd_pct=float((np.maximum.accumulate(daily.cumsum())-daily.cumsum()).max()/scale),
                annual_pct=float(daily.sum()/years/scale), drawdown_pct=float(dd.sum()/scale),
                dd_start_pct=float(from_zero.sum()/scale))


def audit(stop, emit):
    with (S2/'RESULTS.csv').open() as f:
        rows = list(csv.DictReader(f))[:stop-57]
    require(len(rows) == stop-57, 'incomplete round')
    journal = list(map(json.loads, (S2/'journal.jsonl').read_text().splitlines()))
    previous = None
    tests = []
    for n, row in enumerate(rows,58):
        require(int(row['round'])==n-57, 'plan order')
        folder, pins = trace(row,journal)
        def read(name):
            return signed(folder/name, pins[name])
        report = json.loads(read('summary.json'))
        require(report['number']==n and row['decision']==report['decision'], n)
        if n == 72:
            # CARD72v2 retained the first three structurally underpowered contrasts.
            previous_run, = [j for j in journal if j['id']=='r72a' and j['state']=='COMPLETE']
            first = json.loads(signed(DATA/'r72a/summary.json',previous_run['output']['summary.json']))
            require(first['decision']=='INSUFFICIENT' and folder.name=='r72b' and
                    all(not first['scenarios']['base']['tests'][k]['powered'] for k in 'ABC'), '72v1')
            tests.extend([1.,1.,1.])
            emit('PREVIOUS', key='72v1', raw=[1.,1.,1.], rounds=0)
        with np.load(BytesIO(read('signals.npz')),allow_pickle=False) as raw:
            days = raw['days'].astype('datetime64[D]')
        require(len(days)==1709 and np.all(days[1:]>days[:-1]) and str(days[0])=='2015-03-27'
                and str(days[-1])=='2021-12-30' and (previous is None or np.array_equal(days,previous)),
                'shared calendar')
        previous = days
        scenarios = report['scenarios']
        base = scenarios['base']
        result = {tag:{} for tag in 'ABC'}
        for scenario in ('base','b7','late','joint'):
            with np.load(BytesIO(read(scenario+'.npz')), allow_pickle=False) as data:
                for tag in result:
                    calc = rollup(data[tag],days)
                    stats = scenarios[scenario]['arms'][tag]
                    require(round(stats['net']*100)==calc['cents'], (n,scenario,tag,'net'))
                    for field in ('positive_pct','annual_pct','drawdown_pct','portfolio_dd_pct'):
                        require(abs(stats[field]-calc[field])<1e-10, (n,scenario,tag,field))
                    result[tag][scenario] = calc
        for tag,item in result.items():
            rule = base['tests'][tag]
            p = rule['blocks']['21']['p'] if rule['powered'] else 1.
            require(0<=p<=1, 'p')
            tests.append(p)
            emit('CHECKED', key=str(n)+tag, powered=rule['powered'], raw=p,
                 passed=rule['effect'], results=item)
    ordered = sorted(tests)
    emit('PASS', tests=len(tests), minimum_holm=min(1.,ordered[0]*len(ordered)), calls=0)


if __name__ == '__main__':
    end, target = int(sys.argv[1]), sys.argv[2]
    require(58<=end<=97 and re.fullmatch('reversal[0-9]{2}_[0-9]{2}.jsonl', target), 'scope')
    with (HERE/target).open('x') as out:
        def record(event,**items):
            print(json.dumps(dict(event=event,utc=datetime.now(timezone.utc).isoformat(),**items),
                             sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        record('START', last=end, calls=0, code=sha256(Path(__file__).read_bytes()).hexdigest())
        try:
            audit(end,record)
        except BaseException as e:
            record('ERROR', error=str(e)[:200])
            raise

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


def trace(row, journal, source_dir=S2):
    evidence = signed(source_dir/row['verification'], row['verification_sha256']).decode()
    signed(source_dir/row['report'], row['report_sha256'])
    signed(source_dir/'PLAN.csv', row['plan_sha256'])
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


def long_holds(book,day,stock,net,active):
    """Rebuild the settlement calendar from up to ten future marks per entry."""
    require({'sell','buy','next_net'}<=set(book.dtype.names),'holding schema')
    marks = book['future_net']
    require(marks.shape==(len(book),10) and marks.dtype.kind=='i' and marks.dtype.itemsize==8
            and all(book[k].dtype.kind=='i' for k in ('next_net','buy','sell')),'holding types')
    filled = book['q']>0
    require(((0<=book['buy'][filled]) & (book['buy'][filled]<54)
             & (book['sell'][filled]>book['buy'][filled])).all(),'holding slots')
    lengths = np.where(filled,book['sell'].astype(np.int64)//54,0)
    require(((0<=lengths)&(lengths<=10)&(day+lengths<len(net))).all(),'holding horizon')
    if 'due' in book.dtype.names:
        require(book['due'].dtype.kind=='i' and
                ((book['buy'][filled]<book['due'][filled]) &
                 (book['due'][filled]<=book['sell'][filled]) &
                 (book['sell'][filled]%54<=52)).all(),'holding deadline')
        same=filled & (lengths==0)
        if same.any():
            fields=('mark','marks','next_net','future_net','next_bars','future_bars')
            require(set(fields)<=set(book.dtype.names) and
                    all((book[k][same]==0).all() for k in fields),'holding same-day fields')
    future = np.arange(10)<lengths[:,None]
    require((marks[~future]==0).all() and np.array_equal(marks.sum(axis=1),book['next_net']),
            'holding cash')
    # Count every intervening session, including flat days and the sale date.
    # A new position in this schema must start strictly after that date.
    net[day,stock] -= book['next_net']
    for offset in range(1,11):
        used = lengths>=offset
        d,j = day[used]+offset,stock[used]
        require(not active[d,j].any(),'holding overlap')
        active[d,j] = True
        net[d,j] = marks[used,offset-1]
    require(active.sum()==filled.sum()+lengths.sum() and net.sum()==book['net'].sum(),
            'holding reconciliation')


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
    if 'future_net' in book.dtype.names:
        long_holds(book,day,stock,net,active)
    elif 'sell' in book.dtype.names:
        held = book['sell'] >= 54
        if 'next_net' not in book.dtype.names:
            require(not held.any(), 'missing overnight leg')
        else:
            delta = book['next_net']
            require(delta.dtype.kind == 'i' and (delta[~held]==0).all(), 'unmatched overnight leg')
            d, j = day[held], stock[held]
            require((d+1 < size).all() and active[d,j].all() and (book['sell'][held]<108).all(),
                    'invalid overnight interval')
            # A position carried into the next morning may close before a
            # separate order in the same security. Compare actual fill slots.
            reopened = active[d+1,j]
            if reopened.any():
                require('buy' in book.dtype.names and book['buy'].dtype.kind in 'iu'
                        and book['sell'].dtype.kind in 'iu','unproven overnight interval')
                index = np.full((size,17),-1,dtype=int)
                index[day,stock] = np.arange(len(book))
                later = book[index[d[reopened]+1,j[reopened]]]
                sold = book['sell'][held][reopened]-54
                require(((sold<later['buy']) & (later['buy']<54) &
                         (later['buy']<later['sell'])).all(),'overlapping overnight interval')
            # Separate updates also work for consecutive carry days. Mark
            # activity once even when both cash contributions cancel out.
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
    carry = int(((book['sell']>=54)&(book['q']>0)).sum()) if 'sell' in book.dtype.names else 0
    nights = int((book['sell'][book['q']>0]//54).sum()) if 'future_net' in book.dtype.names else carry
    reopened = nights+int((book['q']>0).sum())-int(active.sum())
    require(0<=reopened<=carry,'activity count')
    return dict(cents=int(daily.sum()), carry=carry, nights=nights, reopened=reopened,
                first=int(daily[first].sum()), second=int(daily[~first].sum()),
                no2020=int(daily[yr!=2020].sum()), no_top3=int(np.sort(daily)[:-3].sum()),
                positive_pct=float(np.mean((net>0).sum(axis=0)/np.maximum(1,count))*100),
                portfolio_dd_pct=float((np.maximum.accumulate(daily.cumsum())-daily.cumsum()).max()/scale),
                annual_pct=float(daily.sum()/years/scale), drawdown_pct=float(dd.sum()/scale),
                dd_start_pct=float(from_zero.sum()/scale))


def calendar_breakdown(book, ref, exposure):
    require(len(ref)==len(exposure) and np.isfinite(ref).all() and np.isfinite(exposure).all(),
            'reference values')
    net, active = ledger(book,len(ref))
    own = active.any(axis=1)
    control = (ref!=0)|(exposure>0)
    both = control & own
    return dict(dates=int(both.sum()),net=int(net[both].sum())/100,
                bi=float(ref[both].sum()),additional=int((own&~control).sum()),
                outside=int(net[own&~control].sum())/100,bi_only=float(ref[control&~own].sum()),
                empty=int((~control&~own).sum()))


def registered(stop):
    require(stop>=58,'S2 round before the new plans')
    for index,first in enumerate(range(58,stop+1,40),1):
        folder = S2 if index==1 else S2/f'series{index:02d}'
        require(folder.resolve()==folder and (folder/'PLAN.csv').is_file(),
                'S2 round outside the registered plans')
        yield folder,first


def registry(stop):
    previous = None
    for folder, first in registered(stop):
        with (folder/'PLAN.csv').open() as f:
            require([r['round'] for r in csv.DictReader(f)]==list(map(str,range(1,41))),'40-round plan')
        if previous is not None:
            review=(previous/'REVIEW.md').read_text()
            link='../REVIEW.md' if previous==S2 else '../'+previous.name+'/REVIEW.md'
            require(sha256((previous/'RESULTS.csv').read_bytes()).hexdigest() in review and
                    link in (folder/'ANALYSIS.md').read_text(),'missing prior review')
        count = min(stop-first+1,40)
        with (folder/'RESULTS.csv').open() as f:
            rows = list(csv.DictReader(f))
        require(count<=len(rows)<=40,'incomplete round')
        journal = list(map(json.loads, (folder/'journal.jsonl').read_text().splitlines()))
        for n,row in enumerate(rows[:count],first):
            require(int(row['round'])==n-first+1 and row['report']==f'REPORT{n}.md'
                    and row['verification']==f'VERIFY{n}.md', 'plan order')
            yield n,row,journal,folder
        previous = folder


def audit(stop, emit):
    previous = None
    tests = []
    for n, row,journal,source_dir in registry(stop):
        folder, pins = trace(row,journal,source_dir)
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
        if n==98:
            start,end = [j for j in journal if j['id']=='calendar02a']
            pin = end['output']['reference.npz']
            require(start['state']=='START' and end['state']=='COMPLETE' and start['utc']<=end['utc']
                    and start['code']['PLAN.csv']==row['plan_sha256'],'reference')
            src = signed(DATA/'calendar02a'/'reference.npz',pin)
            with np.load(BytesIO(src),allow_pickle=False) as data:
                require(np.array_equal(days,data['days']),'BI03 calendar')
                ref, exposure = data['net'],data['exp']
            emit('REFERENCE',sha256=pin,days=len(days))
        scenarios = report['scenarios']
        base = scenarios['base']
        result = {tag:{} for tag in 'ABC'}
        for scenario in ('base','b7','late','joint'):
            with np.load(BytesIO(read(scenario+'.npz')), allow_pickle=False) as data:
                for tag in result:
                    calc = rollup(data[tag],days)
                    if 178<=n<=217:
                        require('future_net' in data[tag].dtype.names and calc['reopened']==0,
                                (n,tag,'missing multiday evidence'))
                        require('due' in data[tag].dtype.names and
                                (n>=197 or calc['carry']==np.count_nonzero(data[tag]['q']>0)),
                                (n,tag,'unexpected same-day fill or missing deadline'))
                    if n<166 or (n==166 and tag!='C'):
                        require(not calc['reopened'],(n,tag,'unexpected reentry'))
                    if n>=98 and scenario=='base':
                        split = calendar_breakdown(data[tag],ref,exposure)
                        baseline = report['attribution'][tag]
                        require(report['reference_sha']==pin and set(split)==set(baseline) and
                                all(abs(value-baseline[k])<1e-6 for k,value in split.items()),
                                (n,tag,'attribution'))
                        emit('CALENDAR',key=str(n)+tag,**split)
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
    require(tuple(registered(end)) and re.fullmatch(r'reversal'+str(end)+r'_[0-9]{2}\.jsonl', target), 'scope')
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

"""Audit one ten-trial interval. Input hashes are persisted before reading any monthly data."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import csv
import json
import os
import subprocess
import sys
import numpy as np
from bounds import bounds,union
from spans import describe,compare

LOC = Path(__file__).resolve().parent
SIX = LOC.parent
FIVE = SIX.parent/'series05'
BOOKS = SIX.parents[4]/'data/run/strategy40/S3'


def source(n):
    return FIVE if n==264 else SIX


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group(end):
    return [264,*range(end-9,end+1)]


def binding(end):
    files = [LOC/name for name in ('METHOD.md','bounds.py','test_s3_bounds10.py',
                                    'spans.py','audit10.py','test_s3_spans10.py')]
    for n in group(end):
        files.extend(source(n)/f'{x}{n}.{y}' for x,y in [('log','jsonl'),('out','json'),
                     ('REPORT','md'),('VERIFY','md')])
    files.extend([SIX/'PLAN.csv',FIVE/'PLAN.csv',FIVE/'RESULTS.csv',SIX/'RESULTS.csv'])
    items = [os.path.relpath(f,LOC) for f in files]
    for args in (['ls-files','--error-unmatch'],['diff','--exit-code','HEAD']):
        subprocess.run(['git',*args,'--',*items],cwd=LOC,stdout=subprocess.DEVNULL,check=True)
    data = {k:digest(LOC/k) for k in items}
    raw = (SIX/'RESULTS.csv').read_bytes().splitlines(keepends=True)
    assert len(raw)>=end-268
    data['../RESULTS.csv'] = hashlib.sha256(b''.join(raw[:end-268])).hexdigest()
    return data


def inspect(n):
    base = source(n)
    rows = list(csv.DictReader((base/'RESULTS.csv').open()))
    row = rows[n-(230 if n==264 else 270)]
    assert digest(base/'PLAN.csv')==row['plan_sha256']
    for label in ('report','verification'):
        assert digest(base/row[label])==row[label+'_sha256']
    log = base/f'log{n}.jsonl'
    events = [json.loads(v) for v in log.read_text().splitlines()]
    first,last = events[0],events[-1]
    repo = BOOKS/str(n)/first['attempt']
    assert first['number']==n and first['event']=='START' and last['event']=='COMPLETE'
    assert digest(repo/'journal.jsonl')==digest(log)
    assert digest(repo/'result.json')==digest(base/f'out{n}.json')==last['result']
    raw = json.loads((base/f'out{n}.json').read_text())
    assert raw['s4_unchanged'] and raw['control_error']<=1.e-12
    return repo,raw,{x['name']:x['output'] for x in events if x['event']=='PAIR_AGREES'}


def measure(r):
    c = r['controls']['K0']
    values = {}
    for h in ('h1','h2'):
        line = c['coverage'][h]
        a = bounds(line['series'],line['affected'])
        assert abs(a['total']-c['trading_delta_pp']['main'][h])<1.e-8
        values[h] = a
        for key in ('K0','K1'):
            values[key+h] = r['controls'][key]['equal_exposure'][h]['delta_pp']
    values['joint'] = union(values['h1'],values['h2'])
    values['count'] = r['bootstrap']['nonpositive']
    values['q5'] = r['bootstrap']['q5']
    values['levels'] = {k:r['metrics']['main']['full'][k] for k in ('sharpe','ret','dd','wr')}
    return values


def exposure(n,key):
    repo,doc,pins = inspect(n)
    refs = dict(A='DG',B='EI',C='FJ')[key]+('D' if n==264 else '')
    entries,books,content = {},{},{}
    for label in (key,'K0','K1','H',*refs):
        path = repo/(label+'.npz')
        assert digest(path)==pins[label]
        with np.load(path,allow_pickle=False) as z:
            fields = ('rights','state','months','trades','main_held','main_fills','main_orders',
                      'main_P','main_G','main_C')
            book = {f:z[f] for f in fields}
        books[label] = book
        entries[label],content[label] = describe(book,k0=label=="K0")
        total = doc['ledger'][label]['main']['total_pp']
        assert abs(total-book['trades'][:,3].sum())<1.e-8
    for label,b in books.items():
        if label!=key:
            content[label]['pair'] = compare(books[key],b,entries[key],entries[label])
    nearest = min([k for k in content if k!=key],key=lambda k:content[k]['pair']['distance'])
    return dict(closest=nearest,books=content)


def audit(end,emit):
    points = {}
    for n in group(end):
        _,data,_ = inspect(n)
        for key in 'C' if n==264 else 'ABC':
            item = measure(data['candidates'][key])
            emit('DISTRIBUTION',name=str(n)+key,**item)
            if n!=264:
                points[str(n)+key] = item['count']
    assert len(points)==30
    chosen = sorted(points,key=lambda x:(points[x],x))[:3]
    for name in dict.fromkeys(['264C',*chosen,*(['275C'] if end==279 else [])]):
        emit('EPISODES',name=name,**exposure(int(name[:-1]),name[-1]))
    return dict(order=chosen,count=len(points),additional_trials=0)


def main(end,write):
    assert __debug__ and end in (279,289,299,309)
    pins = binding(end)
    log = LOC/f'logTEN{end}.jsonl'
    if write:
        with log.open('x') as out:
            def emit(event,**fields):
                out.write(json.dumps(dict(event=event,utc=datetime.now(timezone.utc).isoformat(),
                              **fields),allow_nan=False)+'\n')
                out.flush()
                os.fsync(out.fileno())
            emit('START',files=pins)
            try:
                tail = audit(end,emit)
                assert binding(end)==pins
                emit('COMPLETE',**tail)
            except BaseException as e:
                emit('STOP',error=repr(e))
                raise
    else:
        saved = list(map(json.loads,log.read_text().splitlines()))
        assert saved[0]['event']=='START' and saved[0]['files']==pins
        updated = []
        def check(event,**fields):
            updated.append(dict(event=event,**fields))
        check('COMPLETE',**audit(end,check))
        for row in saved:
            del row['utc']
        assert saved[1:]==updated
    print('PASS',digest(log))


if __name__=='__main__':
    main(int(sys.argv[1]),'--write' in sys.argv)

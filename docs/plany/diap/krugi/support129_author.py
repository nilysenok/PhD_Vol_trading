"""Count original opportunities only. Never assign hypothetical fills."""
from pathlib import Path
import math
import json
import os
from collections import defaultdict
import pandas as pd
from retro_books import HERE,RUN,BEGIN,END,check,sha,input_frame,read

NAMES = ('A_PLUS','A_MINUS','B_YES','B_NO','B_EDGE','C_YES','C_NO')


def groups(t,d,e,a,l):
    out = {k:[] for k in NAMES}
    batches = defaultdict(dict)
    net = d.set_index(['den','ticker'],verify_integrity=True).net
    for r in t.itertuples():
        day = pd.Timestamp(r.vhod).normalize()
        check(BEGIN<=day<=END and r.ticker not in batches[day],'entry key')
        if pd.notna(r.vyhod) and pd.Timestamp(r.vyhod).normalize()==day:
            continue
        batches[day][r.ticker] = net.at[(day,r.ticker)]
    for day,book in batches.items():
        total = math.fsum(book.values())
        yes = total>0 and sum(x>0 for x in book.values())*2>len(book)
        for ticker,x in book.items():
            pair = [ticker,str(day.date())]
            out['A_PLUS' if x>0 else 'A_MINUS'].append(pair)
            if x<=0 and len(book)>=2:
                out['B_YES' if yes else 'B_NO'].append(pair)
                if abs(total)<=2e-12:
                    out['B_EDGE'].append(pair)
    signals = {r.source_id:r for r in e.itertuples()}
    check(len(signals)==len(e)==len(a) and set(signals)==set(a.source_id),'event ID')
    evenings = set()
    for r in a.itertuples():
        s = signals[r.source_id]
        check((s.ticker,s.bar,s.signal_time)==(r.ticker,r.bar,r.decision_time),'decision identity')
        if s.reason=='ready':
            check(s.signal_time==s.signal_date+pd.Timedelta(minutes=1070),'evening time')
            evenings.add((s.ticker,s.signal_date))
        else:
            check(s.reason=='day','event type')
    exits = {r.source_id:r.timestamp for r in l.itertuples() if not r.x}
    for r in l.itertuples():
        s = signals[r.source_id]
        check(r.ticker==s.ticker,'ownership')
        if not r.x or s.reason!='day':
            continue
        day = r.timestamp.normalize()
        check(BEGIN<=day<=END and day==s.signal_date,'day purchase')
        if r.source_id not in exits or exits[r.source_id]>=day+pd.Timedelta(hours=18):
            label = 'C_YES' if (s.ticker,day) in evenings else 'C_NO'
            out[label].append([s.ticker,str(day.date())])
    for values in out.values():
        values.sort()
        check(len(set(map(tuple,values)))==len(values),'duplicate')
    return out


def load():
    root = RUN/'diap_c128_author_01/selected'
    evidence = HERE/'c128_evidence.json'
    bindings = read(evidence)
    hashes = {p.name:sha(p) for p in (evidence,HERE/'retro_books.py',HERE.parent/'kartochki/C129_SUPPORT.md')}
    def bound(path):
        actual = sha(path)
        key = str(path.relative_to(HERE.parents[3]))
        check(bindings['sha256'][key]==actual,'C128 binding')
        hashes[key] = actual
        return path
    wanted = {'C128:REF118-S5':['trades','dni'],'C128:ALL-S6':['events','decisions','ledger']}
    tables = {}
    for event in map(json.loads,bound(root/'lifecycle.jsonl').read_text().splitlines()):
        if event['status']!='SUCCESS' or event['name'] not in wanted:
            continue
        name = event['name']
        p = bound(root/event['manifest'])
        check(sha(p)==event['manifest_sha256'] and read(p)['name']==name,'identity')
        v = read(p)['views']['primary']
        for label in wanted[name]:
            rec = v['artifacts'][label]
            check(label not in tables,'inventory')
            hashes[rec['path']] = rec['sha256']
            tables[label] = input_frame(root,rec)
    return dict(groups=groups(*(tables[k] for names in wanted.values() for k in names)),hashes=hashes)


if __name__=='__main__':
    dest = HERE.parent/'state/support129_author.json'
    with dest.with_suffix('.jsonl').open('x') as out:
        def emit(status,**details):
            print(json.dumps(dict(status=status,**details)),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',code=sha(Path(__file__)))
        try:
            values = load()
            with dest.open('x') as stream:
                json.dump(values,stream,indent=2,allow_nan=False)
            emit('SUCCESS',sha256=sha(dest))
        except BaseException as exc:
            emit('ERROR',detail=str(exc))
            raise

"""Match authorized source windows to a direct scan, without market outcomes."""
from collections import Counter
import csv
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
from io import StringIO
import json
import os
from xml.dom.minidom import parseString

import external_clock as e

HERE=e.HERE
ONE=timedelta(days=1)


def sha(data):
    return sha256(data).hexdigest()


def independent(family,manifest):
    rows=[]
    for name,pin in manifest.items():
        if not name.endswith(('.xml','.csv')):
            continue
        path=(e.RAW if name.endswith('.xml') else HERE)/name
        e.need(path.resolve()==path,'path')
        data=path.read_bytes()
        e.need(sha(data)==pin,'pin')
        if name.endswith('.csv'):
            for r in csv.DictReader(StringIO(data.decode('utf-8'))):
                if family=='cbr':
                    rows.append((date.fromisoformat(r['published_day']),date.fromisoformat(r['next_day'])))
                elif family=='fomc':
                    rows.append(tuple(map(date.fromisoformat,[r['published_day'],r['start_day'],r['end_day']])))
                elif r['kind'] not in ('anchor','extra'):
                    split=lambda s:tuple(filter(bool,s.split('|')))
                    rows.append((date.fromisoformat(r['published_local'][:10]),date.fromisoformat(r['effective_date']),
                                 split(r['added']),split(r['removed'])))
        else:
            nodes=parseString(data).getElementsByTagName('Record')
            values={}
            for rec in nodes:
                stamp=rec.getAttribute('Date')
                d=datetime.strptime(stamp,'%d.%m.%Y' if '.' in stamp else '%Y%m%d').date()
                def num(tag):
                    child,=rec.getElementsByTagName(tag)
                    return Decimal(child.firstChild.data.replace(',','.'))
                if name.startswith('fx_'):
                    rows.append((d,num('Value')/num('Nominal')))
                elif name.startswith('bank_'):
                    rows.append((d,num('InRussia'),num('InMoscow')))
                else:
                    key=(d,int(rec.getAttribute('Code')))
                    e.need(key not in values,'duplicate')
                    values[key]=num('Sell')
            if values:
                rows=[(d,x,*(values[d,i] for i in range(1,5))) for d,x in rows]
    return tuple(sorted(rows))


def reference_check(family,view,rows):
    totals=Counter()
    stamps=set()
    financial=family in ('usd','metals','bank')
    conservative=set()
    actual=set()
    for i,row in enumerate(rows):
        d=row[0]
        if family=='bank':
            if d.day==1 or d.weekday()>4:
                actual.add(d)
            if i==0 or rows[i-1][0].strftime('%Y%m')!=d.strftime('%Y%m'):
                conservative.add(d)
    checked=0
    day=e.FIRST
    while day<=e.LAST:
        lag=timedelta(days=2 if family=='fomc' else 1)
        available=tuple(r for r in rows if r[0]<=day-lag)
        if not financial:
            e.need(view(day)==available,'notice mismatch')
            checked+=1
            if available:
                stamps.update(r[1] for r in available)
        else:
            for n in (1,2,6,21):
                last=available[-n:]
                for extra in ((False,True) if family=='bank' else (False,)):
                    excluded=actual|conservative if extra else actual
                    okay=len(last)==n and not any(r[0] in excluded for r in last)
                    got=view(day,n,extra)
                    e.need(got==(last if okay else ()),'numeric window')
                    checked+=1
                    if got and day==got[-1][0]+ONE:
                        totals[f'{int(extra)}:{n}']+=1
                        stamps.add(got[-1][0])
        day+=ONE
    return dict(rows=len(rows),dates=(e.LAST-e.FIRST).days+1,checks=checked,updates=totals,distinct=len(stamps))


def run():
    path=HERE/'clock_01.jsonl'
    with path.open('x') as out:
        def emit(event,**fields):
            print(json.dumps(dict(event=event,utc=datetime.now(timezone.utc).isoformat(),
                                  calls=0,return_tests=0,**fields),sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        code={f:sha((HERE/f).read_bytes()) for f in ('external_clock.py','CLOCK.md','clock_check.py','test_external_clock.py')}
        sources={s:e.spec(s) for s in e.FAMILIES}
        emit('START',inputs=sources,code=code)
        try:
            checks=0
            for family,spec in sources.items():
                emit('BEGIN',family=family)
                def gate(candidate):
                    logs=list(map(json.loads,path.read_bytes().splitlines()))
                    return (logs[0]['event']=='START' and logs[0]['inputs'][family]==spec==candidate
                            and (logs[-1]['event'],logs[-1]['family'])==('BEGIN',family)
                            and all(sha((HERE/f).read_bytes())==pin for f,pin in code.items()))
                view=e.load(family,gate)
                result=reference_check(family,view,independent(family,spec))
                e.need(gate(spec),'source changed')
                checks+=result['checks']
                emit('MATCH',family=family,**result)
            emit('PASS',checks=checks)
        except BaseException as exc:
            emit('STOP',kind=type(exc).__name__,reason=str(exc)[:100])
            raise


if __name__=='__main__':
    run()

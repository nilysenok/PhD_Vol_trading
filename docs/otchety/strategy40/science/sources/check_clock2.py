"""Independent prefix audit of already signed sources. No clocks from strategy code."""
from datetime import date, timedelta
from decimal import Decimal
import csv
from io import StringIO
import json
from xml.dom.minidom import parseString

from bank_shape import digest, write
import research_clock as c

FAMILIES={'bls':2,'ruonia':1,'ust':2}
FACTS='f66815e4aaba43d8777cec6aeb53ac93f7c4c0477d349ba3de34849020794723'


def verify(raw,family):
    if family=='bls':
        items=csv.DictReader(StringIO(raw.decode()))
        return [(date.fromisoformat(x['day']),date.fromisoformat(x['announcement_for_next']))
                for x in items if x['announcement_for_next']]
    if family=='ruonia':
        result=[]
        with parseString(raw) as doc:
            for node in doc.getElementsByTagNameNS('*','ro'):
                v={i.localName:''.join(t.data for t in i.childNodes)
                   for i in node.childNodes if i.nodeType==i.ELEMENT_NODE}
                if v.get('DateUpdate'):
                    result.append((date.fromisoformat(v['DateUpdate'].split('T')[0]),
                                   date.fromisoformat(v['D0'].split('T')[0]),
                                   Decimal(v['ruo']),Decimal(v['vol']) if v.get('vol') else None))
        return sorted(result)
    c.need(family=='ust','scope')
    result=[]
    for row in json.loads(raw)['data']:
        p,d,i=[int(row[key+'_accepted']) for key in ('primary_dealer','direct_bidder','indirect_bidder')]
        result.append((date.fromisoformat(row['auction_date']),int(row['security_term'][0]),
                       Decimal(row['bid_to_cover_ratio']),int(row['offering_amt']),p+d+i,p,d,i))
    return sorted(result)


def compare(view,rows,lag):
    counts=[]
    for extra in (False,True):
        last=0
        changes=[0,0]
        for offset in range(2556):
            day=date(2015,1,1)+timedelta(days=offset)
            k=sum((day-r[0]).days>=lag+extra for r in rows)
            got=view(day,extra=extra)
            c.need(len(got)==k and got==tuple(rows[:k]),'different prefixes')
            if k>last:
                changes[int(day.year>2018)]+=1
            last=k
        c.need(day==date(2021,12,30),'last day')
        counts.append(dict(records=last,updates=changes))
    return counts


def run():
    names=['CLOCK2.md','check_clock2.py','research_clock.py','test_research_clock.py',
           'bank_shape.py','cbr_fx.py']
    code={n:digest((c.HERE/n).read_bytes()) for n in names}
    pins={f:c.spec(f) for f in FAMILIES}
    c.need(sum(map(len,pins.values()))==8,'pins')
    with (c.HERE/'clock2_01.jsonl').open('x') as out:
        write(out,'START',code=code,pins=pins,prior=FACTS)
        try:
            for f,lag in FAMILIES.items():
                calls=[]
                write(out,'BEGIN',family=f)
                def gate(s):
                    calls.append(s)
                    return len(calls)<=2 and s==pins[f] and not out.closed
                view=c.load(f,gate)
                c.need(len(calls)==2,'gate')
                if f=='bls':
                    path=c.HERE/'bls_facts.csv'
                    sha=FACTS
                else:
                    (key,sha),=[(k,v) for k,v in pins[f].items() if '/' in k]
                    path=c.RAW/key
                c.need(path.resolve(strict=True)==path,'path')
                raw=path.read_bytes()
                c.need(digest(raw)==sha,'pin')
                rows=verify(raw,f)
                counts=compare(view,rows,lag)
                write(out,'CHECKED',family=f,n=len(rows),days=2556,normal=counts[0],extra=counts[1])
            c.need(all(digest((c.HERE/k).read_bytes())==v for k,v in code.items()),'code drift')
            write(out,'PASS',families=3,checks=3*2*2556)
        except BaseException as e:
            write(out,'STOP',reason=repr(e)[:160])
            raise


if __name__=='__main__':
    run()

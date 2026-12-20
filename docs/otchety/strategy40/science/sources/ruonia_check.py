"""Independent offline audit of RUONIA release dates, without stock outcomes."""
from collections import Counter
from datetime import date, time, timedelta
from decimal import Decimal
import json
import re
from xml.dom.minidom import parseString
from bank_shape import digest, write
from cbr_fx import HERE, ROOT, FIRST, LAST, need, parts
from deposit_check import read

PIN='665f6f0bfd7ec1c10b5b1b58ec7702667f1058c6b537c5fcece8b6a3ba0451e2'
END=date(2021,12,24)
DATE=date.fromisoformat
PRESS={'2021-10-29':'2021-11-01','2021-11-01':'2021-11-02','2021-11-02':'2021-11-03',
       '2021-11-03':'2021-11-08','2021-11-30':'2021-12-01'}
RESERVE=['2021-05-14','2021-05-17','2021-05-18']


def stamp(value,d):
    if not value:
        return None,None
    m=re.fullmatch(r'(\d{4}-\d\d-\d\d)T(\d\d:\d\d:\d\d)(?:\.(\d{1,7}))?\+03:00',value)
    need(m,'Moscow clock')
    dt,clock,ticks=m.groups()
    t=time.fromisoformat(clock)
    need(d<DATE(dt)<=LAST,'time range')
    late=t>time(15) or (t==time(15) and int(ticks or '0')>0)
    return DATE(dt),late


def records(raw,lo,hi):
    need(b'<!' not in raw and b'\0' not in raw and FIRST<=lo<=hi<=END,'bounds')
    rows=[]
    with parseString(raw) as doc:
        block,=doc.getElementsByTagNameNS('*','Ruonia')
        for node in block.childNodes:
            if node.nodeType!=node.ELEMENT_NODE:
                continue
            need(node.localName=='ro','row')
            fields={}
            for f in node.childNodes:
                if f.nodeType==f.ELEMENT_NODE:
                    k=f.localName
                    need(k in ('D0','ruo','vol','DateUpdate') and k not in fields,'field')
                    need(all(c.nodeType==c.TEXT_NODE for c in f.childNodes),'scalar')
                    fields[k]=''.join(c.data for c in f.childNodes)
            label=fields['D0']
            need(re.fullmatch(r'\d{4}-\d\d-\d\dT00:00:00(?:Z|[+-]\d\d:\d\d)?',label),'D0')
            d=DATE(label[:10])
            need(lo<=d<=hi,'D0 scope')
            pub,late=stamp(fields.get('DateUpdate'),d)
            for x in ('ruo','vol'):
                if fields.get(x):
                    v=Decimal(fields[x])
                    need(v.is_finite() and v>0,'nonpositive')
            need(fields['ruo'],'missing rate')
            rows.append((d,pub,late,bool(fields.get('vol')),tuple(sorted(fields.items()))))
    need(rows and len(set(d for d,*_ in rows))==len(rows),'unique')
    return sorted(rows)


def count(rows,lag):
    need(lag in (1,2),'lag')
    usable,changes,by_year=Counter(),Counter(),Counter()
    prev=None
    for d,pub,late,vol,_ in rows:
        day=pub+timedelta(days=lag) if pub and vol else None
        if day and day<=LAST:
            part='R1' if day.year<=2018 else 'R2'
            usable[part]+=1
            by_year[day.year]+=1
            if prev and prev<day:
                changes[part]+=1
        prev=day
    return dict(level=usable,change=changes,by_year=by_year)


def check(rows):
    known=[(d,p) for d,p,*_ in rows if p]
    need(all(a<c and b<d for (a,b),(c,d) in zip(known,known[1:])),'publication order')
    observed={str(d):str(p) for d,p in known}
    matched={k:observed.get(k)==v for k,v in PRESS.items()}
    miss=[(str(d),str(p)) for d,p,late,vol,_ in rows if not vol]
    n=known[0][0]
    gaps=sum(d>n and not p for d,p,*_ in rows)
    times=Counter(p.year for _,p in known)
    after=Counter(p.year for _,p,late,*_ in rows if late)
    return dict(n=len(rows),first=str(n),first_update=str(known[0][1]),last_update=str(known[-1][1]),
                unstamped=len(rows)-len(known),later_gaps=gaps,known=times,late=after,press=matched,
                reserve_D0=[d for d,p in miss]==RESERVE,reserve_published=[p for d,p in miss]==RESERVE,
                missing_volume=miss,one=count(rows,1),two=count(rows,2))


def load():
    r=list(map(json.loads,read(HERE/'ruonia_02.jsonl',PIN).splitlines()))
    need([v['event'] for v in r]==['START']+8*['REQUEST','BYTES','CHECKED']+['PASS'],'prior')
    chunks=[]
    for j,(name,a,b) in enumerate(parts()):
        b=min(b,END)
        query,data,info=r[1+3*j:4+3*j]
        need((query['first'],query['last'],info['file'])==(str(a),str(b),name),'request')
        raw=read(ROOT/'ruonia_02'/(name+'.xml'),data['sha'])
        need(len(raw)==data['size'],'raw length')
        chunks.append((raw,a,b,info['n']))
    segments=[]
    for raw,lo,hi,n in chunks:
        group=records(raw,lo,hi)
        need(len(group)==n,'record count')
        segments.append(group)
    need(segments[0]==sum(segments[1:],[]),'annual')
    return segments[0]


def run():
    code={n:digest(read(HERE/n)) for n in ('ruonia_check.py','test_ruonia_check.py','RUONIA_CHECK.md',
                                           'bank_shape.py','cbr_fx.py','deposit_check.py')}
    with (HERE/'ruonia_check_01.jsonl').open('x') as out:
        write(out,'START',code=code,prior=PIN)
        try:
            result=check(load())
            write(out,'PASS',**result)
            print(result)
        except BaseException as e:
            write(out,'STOP',kind=type(e).__name__,reason=str(e)[:90])
            raise


if __name__=='__main__':
    run()

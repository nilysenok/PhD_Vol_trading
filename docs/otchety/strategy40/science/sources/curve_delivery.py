"""Independent calendar with explicit first permissible dates. No equity panel."""
from collections import Counter
from datetime import date, timedelta
from xml.dom.minidom import parseString
from bank_shape import write
from curve_available import c, load, spec
from curve_check import independent


def witness(raw):
    with parseString(raw) as doc:
        return sorted(date.fromisoformat(i.firstChild.data.split('T')[0]) for i in
                      doc.getElementsByTagNameNS('*','DateUpdate') if i.firstChild)


def mapped(curves,releases,lower):
    pending=[]
    for d,grid in sorted(curves.items()):
        if d>=lower:
            next_day=next((p for p in releases if p>d),None)
            if next_day:
                pending.append((next_day+timedelta(days=1),(d,grid[0],grid[4],grid[8])))
    return pending


def proof(pending,view,strict):
    batches=Counter()
    waits=Counter()
    for t,r in pending:
        batches[t]+=1
        waits[(t-r[0]).days]+=1
    current=[]
    premature=[0,0]
    for i in range(2556):
        day=date(2015,1,1)+timedelta(days=i)
        current.extend(row for t,row in pending if t==day)
        actual=view(day,strict)
        c.need(len(actual)==len(current) and (not current or actual[-1]==current[-1]),'calendar boundary')
        if batches[day]>0:
            c.need(actual==tuple(current),'whole block')
        if any(day<rdy and (day-v[0]).days>=2 for rdy,v in pending):
            premature[int(day.year>2018)]+=1
    c.need(len(current)==len(pending) and day==date(2021,12,30),'endpoint')
    years={}
    for cutoff in (True,False):
        subset=[k for k in batches if (k.year<=2018)==cutoff]
        years['R1' if cutoff else 'R2']=dict(stamps=len(subset),curves=sum(batches[d] for d in subset),
                                           multi=sum(batches[d]>1 for d in subset))
    return dict(periods=years,dates=len(batches),rows=len(pending),early_mornings=premature,
                delays=waits,maximum_batch=max(batches.values()))


def run():
    code={n:c.digest(c.HERE/n)[1] for n in ('CURVE_AVAILABLE.md','curve_check.py','curve_delivery.py',
                                            'test_curve_available.py')}
    pins=spec()
    with (c.HERE/'curve_delivery01.jsonl').open('x') as out:
        write(out,'START',code=code,pins=pins)
        calls=[]
        try:
            def active(s):
                calls.append(s)
                return s==pins and not out.closed and len(calls)<=4
            view=load(active)
            c.need(len(calls)==4,'checks')
            def checked(name):
                raw,pin=c.digest(c.RAW/name)
                c.need(pin==pins[name],'SHA')
                return raw
            quotes=independent(checked('curve_01/all.xml'),'all')
            days=witness(checked('ruonia_02/all.xml'))
            for strict,lower in ((False,date(2017,9,11)),(True,date(2018,1,3))):
                pending=mapped(quotes,days,lower)
                write(out,'CHECKED',strict=strict,**proof(pending,view,strict))
            c.need(pins==spec() and all(v==c.digest(c.HERE/k)[1] for k,v in code.items()),'hash')
            write(out,'PASS',days=2556,comparisons=5112)
        except BaseException as e:
            write(out,'STOP',reason=repr(e)[:160])
            raise


if __name__=='__main__':
    run()

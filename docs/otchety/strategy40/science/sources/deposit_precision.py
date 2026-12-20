"""Quality of the archived presentation of CBR weekly auction amounts, no securities."""
from collections import Counter
import json
from datetime import date
from decimal import Decimal as D
from deposit_check import PIN, PRINTS, read, extract
from cbr_fx import FIRST,LAST,HERE,ROOT,need
from bank_shape import digest,write

PREVIOUS='0304447012ea532fff01c8f7da9dcd956cee4be32a30630b2bf8ed0d7ea021eb'
VOLUMES=('PredlVolume','PrivlVolume','MaxVolume')


def grid(series):
    return min(D(10)**min(0,x.normalize().as_tuple().exponent) for x in series)


def feasible(x,y,z):
    return max(y[0],min(x[0],z[0]))<=min(y[1],min(x[1],z[1]))


def report(rows):
    months=[]
    for line in PRINTS.splitlines():
        day,*values=line.split()
        months.append((date.fromisoformat(day),list(map(D,values[2:4]))))
    checks={}
    for i,k in enumerate(VOLUMES[:2]):
        pairs=[(D(rows[t][k]),v[i]) for t,v in months]
        err=max(abs(x-y) for x,y in pairs)
        checks[k]=dict(maximum=str(err),same=[sum(x.quantize(s)==y.quantize(s) for x,y in pairs)
                                             for s in map(D,('1','.1','.01'))],
                       scales={str(s):sum(abs(x/s-y)<=D('.005') for x,y in pairs) for s in (1,1000,10**6,10**9)},
                       precision=Counter(-x.normalize().as_tuple().exponent for x,y in pairs))
    result={}
    for year in sorted(set(d.year for d in rows)):
        year_rows={d:[D(r[k]) for k in VOLUMES] for d,r in rows.items() if d.year==year}
        g=[grid(a) for a in zip(*year_rows.values())]
        count=Counter()
        extreme=D(0)
        dates=[]
        for d,(x,y,z) in year_rows.items():
            need(min(x,y,z)>0,'nonpositive volume')
            a,b,c=[(v-step/2,v+step/2) for v,step in zip((x,y,z),g)]
            extreme=max(extreme,abs(y-min(x,z)))
            if y!=min(x,z):
                dates.append(str(d))
            count['inconsistent']+=int(not feasible(a,b,c))
            count['more']+=int(b[0]>a[1])
            count['less']+=int(a[0]>b[1])
            count['ambiguous']+=int(a[0]<=b[1] and b[0]<=a[1])
            count['below_limit']+=int(a[1]<c[0])
            count['above_limit']+=int(a[0]>c[1])
        result[str(year)]=dict(n=len(year_rows),step=list(map(str,g)),counts=count,
                               dates=dates,largest=str(extreme))
    return dict(sample=checks,years=result)


def run():
    code={n:digest(read(HERE/n)) for n in ('deposit_check.py','deposit_precision.py',
        'test_deposit_precision.py','DEPOSIT_PRECISION.md','cbr_fx.py','bank_shape.py')}
    with (HERE/'deposit_precision_01.jsonl').open('x') as out:
        write(out,'START',code=code,previous=PREVIOUS,pin=PIN)
        try:
            last=[json.loads(line) for line in read(HERE/'deposit_check_01.jsonl',PREVIOUS).splitlines()]
            need(last[-1]['event']=='CHECKED' and code['deposit_check.py']==last[0]['code']['deposit_check.py'],'prior')
            waves=[json.loads(line) for line in read(HERE/'deposit_01.jsonl',PIN).splitlines()]
            need(waves[3]['file']=='all' and waves[2]['event']=='BYTES','source')
            xml=read(ROOT/'deposit_01/all.xml',waves[2]['sha'])
            full=extract(xml,FIRST,LAST)
            weekly={d:dict(v) for d,v in full if dict(v)['DepoTerm'].strip()=='1W'}
            need(len(full)==431 and len(weekly)==275,'coverage')
            result=report(weekly)
        except BaseException as e:
            write(out,'STOP',kind=type(e).__name__)
            raise
        write(out,'CHECKED',**result)
        print(result['sample'])
        for y,stats in result['years'].items():
            print(y,stats['step'],stats['largest'],dict(stats['counts']))


if __name__=='__main__':
    run()

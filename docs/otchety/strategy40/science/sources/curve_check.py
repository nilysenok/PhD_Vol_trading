"""Second reader and proof that curvature cannot be replaced by a linear slope rule."""
from datetime import date, timedelta
from fractions import Fraction as Q
import json
from xml.dom.minidom import parseString

from bank_shape import write
import curve_clock as c

FIRST=date(2015,1,1)
LAST=date(2021,12,24)
PARTS=((2015,2016),(2017,2017),(2018,2018),(2019,2021))
TERMS=['0_25','0_5','0_75','1_0','2_0','3_0','5_0','7_0','10_0','15_0','20_0','30_0']


def independent(raw,year):
    c.need(b'<!' not in raw and b'\x00' not in raw,'XML')
    seen={}
    with parseString(raw) as document:
        for record in document.getElementsByTagNameNS('*','ZCYC'):
            vals={k.localName:k.firstChild.data for k in record.childNodes if k.nodeType==k.ELEMENT_NODE}
            stamp=date.fromisoformat(vals.pop('D0').split('T')[0])
            c.need(len(vals)==12 and FIRST<=stamp<=LAST and
                   (year=='all' or stamp.year==int(year)) and stamp not in seen,'record')
            seen[stamp]=tuple(Q(vals['v_'+k]) for k in TERMS)
    c.need(seen,'empty')
    return seen


def determinant(grid,epsilon=Q(1,100)):
    # Expand positives and negatives independently to enclose all possible determinants.
    low=high=Q(0)
    for j in range(3):
        for direction in (1,-1):
            lo=hi=Q(direction)
            for i in range(3):
                x=grid[i][(j+direction*i)%3]
                values=[a*b for a in (lo,hi) for b in (x-epsilon,x+epsilon)]
                lo,hi=min(values),max(values)
            low+=lo
            high+=hi
    return low,high


def evidence(rows):
    changes=[tuple(y-x for x,y in zip(prev[1:],cur[1:])) for prev,cur in zip(rows,rows[1:])]
    robust=0
    sample=None
    for i in range(len(changes)-2):
        a,b=determinant(changes[i:i+3])
        if a>0 or b<0:
            robust+=1
            if sample is None:
                sample=dict(dates=[str(t[0]) for t in rows[i:i+4]],lower=str(a),upper=str(b))
    return dict(observations=len(rows),robust=robust,windows=max(0,len(rows)-3),example=sample)


def gate_files():
    raw,pin=c.digest(c.HERE/'curve_01.jsonl')
    c.need(pin==c.LOG,'first receipt')
    rows=[json.loads(line) for line in raw.splitlines()]
    c.need([r['event'] for r in rows]==['START']+8*['QUERY','BYTES','CHECKED']+['PASS'],'stages')
    years={}
    for i,name in enumerate(['all',*map(str,range(2015,2022))]):
        rec=rows[2+i*3]
        c.need(rec['name']==name,'part')
        raw,pin=c.digest(c.RAW/f'curve_01/{name}.xml')
        c.need(pin==rec['sha'] and len(raw)==rec['size'],'raw')
        book=independent(raw,name)
        if i==0:
            full=book
        else:
            c.need(not years.keys()&book.keys(),'overlap')
            years.update(book)
    c.need(years==full and len(full)==1761,'annual')
    return [(d,v[0],v[4],v[8]) for d,v in sorted(full.items())]


STOP='231876bb23aebe82e47f31f687d063467917fba7ce758a0d5910d882dba12266'


def unchanged(code):
    return all(c.digest(c.HERE/k)[1]==v for k,v in code.items())


def run():
    code={n:c.digest(c.HERE/n)[1] for n in ('CURVE_CHECK.md','curve_check.py','test_curve_check.py',
                                            'CURVE_RETRY.md','test_curve_retry.py')}
    inputs=c.spec()
    with (c.HERE/'curve_check_02.jsonl').open('x') as out:
        write(out,'START',code=code,inputs=inputs,prior=STOP)
        live=[]
        def gate(s):
            live.append(s)
            return s==inputs and not out.closed and len(live)<=2
        try:
            path=c.HERE/'curve_check_01.jsonl'
            raw,prior=c.digest(path)
            c.need(prior==STOP,'prior stop')
            old=[json.loads(line) for line in raw.splitlines()]
            c.need(old[0]['inputs']==inputs and old[-1]['event']=='STOP','previous inputs')
            rows=gate_files()
            view=c.load(gate)
            c.need(len(live)==2,'access')
            for n in (2,3):
                cursor=0
                expected=[]
                for i in range(2556):
                    d=FIRST+timedelta(days=i)
                    while cursor<len(rows) and (d-rows[cursor][0]).days>=n:
                        expected.append(rows[cursor])
                        cursor+=1
                    got=view(d,n==3)
                    c.need(len(got)==cursor and (not got or got[-1]==expected[-1]),'cutoff')
                    if expected and (d-expected[-1][0]).days==n:
                        c.need(got[-1]==rows[cursor-1],'value')
                c.need(d==date(2021,12,30) and got==tuple(expected)==tuple(rows),'end')
                write(out,'CLOCK',days=i+1,lag=n,records=cursor)
            for a,b in PARTS:
                write(out,'RANK',first=a,last=b,**evidence([x for x in rows if a<=x[0].year<=b]))
            c.need(inputs==c.spec() and unchanged(code) and c.digest(path)[1]==prior,'drift')
            def body(records):
                return [{k:v for k,v in r.items() if k!='utc'} for r in records]
            new=[json.loads(line) for line in (c.HERE/'curve_check_02.jsonl').read_bytes().splitlines()]
            c.need(body(new[1:])==body(old[1:-1]),'different statistics')
            write(out,'PASS',dates=len(rows),cells=len(rows)*12)
        except BaseException as e:
            write(out,'STOP',reason=repr(e)[:160])
            raise


if __name__=='__main__':
    run()

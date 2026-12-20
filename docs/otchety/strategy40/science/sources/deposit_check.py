"""Independent DOM reading, verified against the CBR bulletin table 2.15."""
from collections import Counter
from decimal import Decimal as D
from datetime import date
import json
from xml.dom.minidom import parseString
from cbr_fx import HERE, ROOT, need, parts
from bank_shape import digest, write

PIN='42004493a3479271c0518430d6f0e2baec4bde5196f29ee75f94957b4b04ba70'
# Day, institutions, regions, bids, attracted, min, max, cut-off, average.
PRINTS="""2018-11-06 257 61 1608.80 1608.80 7.25 7.50 7.50 7.46
2018-11-13 249 61 1692.30 1692.30 7.30 7.50 7.50 7.47
2018-11-20 253 61 1636.00 1636.00 7.30 7.50 7.50 7.46
2018-11-27 238 61 1358.90 1358.90 1.48 7.50 7.50 7.47
2018-12-04 250 60 1521.80 1330.00 7.30 7.50 7.48 7.46
2018-12-11 241 59 1444.70 1444.70 7.30 7.50 7.50 7.47
2018-12-18 251 60 1403.20 1403.20 7.45 7.75 7.75 7.72
2018-12-25 238 60 1229.10 1229.10 7.45 7.75 7.75 7.70
2019-01-09 231 58 1295.98 1295.98 7.48 7.75 7.75 7.73
2019-01-15 250 58 1240.15 1240.15 7.57 7.75 7.75 7.73
2019-01-22 247 60 993.70 993.70 7.57 7.75 7.75 7.72
2019-01-29 235 60 1300.16 1300.16 7.57 7.75 7.75 7.73"""
COLUMNS='KOTotal RegionTotal PredlVolume PrivlVolume MinRate MaxRate CutRate AverRate'.split()


def read(path,h=None):
    need(path.resolve(strict=True)==path and path.is_file() and path.stat().st_nlink==1,'input file')
    buf=path.read_bytes()
    need(h is None or digest(buf)==h,'signature')
    return buf


def extract(buf,a,b):
    need(b'<!' not in buf and b'\x00' not in buf,'unsafe XML')
    result=[]
    with parseString(buf) as tree:
        for node in tree.getElementsByTagNameNS('*','Idp'):
            terms=[n for n in node.childNodes if n.nodeType==n.ELEMENT_NODE]
            fields={v.localName:''.join(x.data for x in v.childNodes if x.nodeType==x.TEXT_NODE)
                    for v in terms}
            day=date.fromisoformat(fields['DateENT'][:10])
            need(a<=day<=b and len(terms)==len(fields),'date or fields')
            result.append((day,tuple(sorted(fields.items()))))
    return sorted(result)


def compare(records):
    proof={}
    for line in PRINTS.splitlines():
        day,*values=line.split()
        proof[date.fromisoformat(day)]=dict(zip(COLUMNS,map(D,values)))
    scales=(1,1000,10**6,10**9)
    answers={}
    for c in COLUMNS:
        tol=D(0) if c in COLUMNS[:2] else D('0.005')
        choices=scales if c in COLUMNS[2:4] else (1,)
        matches={k:sum(abs(D(records[t][c])/k-f[c])<=tol for t,f in proof.items()) for k in choices}
        answers[c]=dict(count=matches,accepted=[k for k,v in matches.items() if v==len(proof)])
    return answers


def classify(r):
    if r.get('Comment','').strip():
        return 'comment'
    x,y,z=[D(r[k]) for k in ('PredlVolume','PrivlVolume','MaxVolume')]
    need(all(v.is_finite() for v in (x,y,z)),'finite')
    if min(x,y,z)<=0:
        return 'unknown'
    if y>x:
        return 'excess'
    return ('full' if x==y else 'short')+('_minimum' if y==min(x,z) else '_other')


def inspect():
    log=[json.loads(line) for line in read(HERE/'deposit_01.jsonl',PIN).splitlines()]
    need([v['event'] for v in log]==['START']+8*['REQUEST','BYTES','CHECKED']+['PASS'],'sequence')
    annual=[]
    for i,(tag,a,b) in enumerate(parts()):
        req,meta,end=log[1+3*i:4+3*i]
        need((req['first'],req['last'],end['file'])==(str(a),str(b),tag),'dates')
        buf=read(ROOT/'deposit_01'/(tag+'.xml'),meta['sha'])
        rows=extract(buf,a,b)
        need(len(rows)==end['n'] and len(buf)==meta['size'],'shape')
        if tag=='all':
            full=rows
        else:
            annual.extend(rows)
    need(full==annual and len(full)==431,'agreement')
    weekly={d:dict(v) for d,v in full if dict(v)['DepoTerm'].strip()=='1W'}
    need(len(weekly)==275,'weekly dates')
    counts={str(y):Counter(classify(v) for t,v in weekly.items() if t.year==y) for y in range(2015,2022)}
    cases=Counter(t for t,v in full)
    return dict(checks=compare(weekly),weekly=counts,mixed=sum(n>1 for n in cases.values()),
                printed=len(PRINTS.splitlines()),unique=len(cases),days=len(weekly),
                dates_by_weekday=Counter(t.weekday() for t in weekly))


def run():
    code={n:digest(read(HERE/n)) for n in ['deposit_check.py','test_deposit_check.py','DEPOSIT_CHECK.md',
                                          'cbr_fx.py','bank_shape.py']}
    with (HERE/'deposit_check_01.jsonl').open('x') as out:
        write(out,'START',code=code,source=PIN)
        try:
            result=inspect()
        except BaseException as e:
            write(out,'STOP',kind=type(e).__name__)
            raise
        write(out,'CHECKED',**result)
        print(result)


if __name__=='__main__':
    run()

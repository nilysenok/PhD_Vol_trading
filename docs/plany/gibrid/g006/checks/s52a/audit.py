"""S52-A. Independent audit of archived index only. Run from this directory."""
from datetime import datetime, date, timedelta
from pathlib import Path
from urllib.parse import urlencode
from http.client import HTTPSConnection
from hashlib import sha256
import csv
import json
import re
import sys

PIN = "be986b02f6303a83126be65788056b3778728e968c3f9ce9ccb2739a63aa3240"
HOST = 'web.archive.org'
PREFIX = 'www.cmegroup.com/daily_bulletin/current/'
FILES = {'09':'Section09_Interest_Rate_Futures.pdf',
         '10':'Section10_Interest_Rate_Futures_Continued.pdf'}
COLS = ['timestamp','original','mimetype','digest']
def path(key):
    return '/cdx/search/cdx?' + urlencode(dict(url=PREFIX+FILES[key], output='json',
        **{'from':'20140101000000','to':'20191231235959'},
        filter='statuscode:200',fl=','.join(COLS),limit='10000'))

def check(test):
    if not test:
        raise ValueError('invariant failed')

def digest(blob):
    return sha256(blob).hexdigest()

def validate(blob, key):
    a = json.loads(blob)
    check(isinstance(a, list))
    if not a:
        return []
    check(a[0]==COLS and len(a)-1 < 10000)
    stem, suffix = (PREFIX+FILES[key]).split('/',1)
    urls = {proto+'://'+stem+port+'/'+suffix
            for proto in ('http','https') for port in ('',':80')}
    records = []
    for row in a[1:]:
        check(isinstance(row,list) and len(row)==4 and all(isinstance(s,str) for s in row))
        ts,url,mime,token = row
        check(url in urls and re.fullmatch('[0-9]{14}',ts))
        check('20140101000000' <= ts <= '20191231235959')
        stamp = datetime.strptime(ts,'%Y%m%d%H%M%S')
        records.append((stamp,mime,token))
    return records

def relevant(mime,token):
    return mime=='application/pdf' and token not in ('','-')

def usable(rows):
    valid, first = [], {}
    for ts,m,t in rows:
        if relevant(m,t):
            valid.append((ts,t))
            first[t] = min(first.get(t,ts),ts)
    return valid,set(dt.date() for dt in first.values())

def annual(k,rows):
    valid, first = usable(rows)
    for y in range(2014,2020):
        raw = [(ts,m,t) for ts,m,t in rows if ts.year==y]
        hits = [(ts,t) for ts,t in valid if ts.year==y]
        days = {ts.date() for ts,t in hits}
        yield dict(section=k,year=y,rows=len(raw),stamps=len({ts for ts,m,t in raw}),
            days=len({ts.date() for ts,m,t in raw}),months=len({ts.month for ts,m,t in raw}),
            pdf_digest=sum(relevant(m,t) for ts,m,t in raw),
            other=sum(m!='application/pdf' for ts,m,t in raw),
            empty=sum(t in ('','-') for ts,m,t in raw),
            accepted=len(hits),valid_days=len(days),valid_months=len({d.month for d in days}),
            digests=len({t for ts,t in hits}),new_days=sum(d.year==y for d in first))

def dates(rows):
    hits, first = usable(rows)
    return {ts.date() for ts,t in hits},first

def unions(panel):
    (a,c),(b,d) = [dates(panel[k]) for k in FILES]
    for year in range(2014,2020):
        def count(s):
            return sum(dt.year==year for dt in s)
        yield dict(year=year,both=count(a&b),either=count(a|b),first_both=count(c&d),
            first_either=count(c|d),only09=count(a-b),only10=count(b-a))

def cumulative(panel):
    (a,c),(b,d) = [dates(panel[k]) for k in FILES]
    for end in (2016,2018):
        for j in range((end-2015)*4+1):
            cut = date(2015+j//4,1+3*(j%4),1)
            def count(s):
                return sum(dt+timedelta(days=2)<cut for dt in s)
            yield dict(end=end,cut=cut.isoformat(),left=count(a),right=count(b),both=count(a&b),
                new09=count(c),new10=count(d),new_both=count(c&d))

def table(filename,records):
    records=list(records)
    with Path(filename).open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)

def test():
    url = 'http://'+PREFIX+FILES['09']
    def r(s,t='abc',m='application/pdf',u=url):
        return [s,u,m,t]
    def parse(rows):
        return validate(json.dumps([COLS]+rows).encode(),'09')
    rows = [r('20141229120000'),r('20141229120000'),r('20141229130000','d'),
            r('20141230120000','j'),r('20141231120000','-'),
            r('20141231120001','xyz','text/html'),r('20141231120002',''),
            r('20150101120000'),r('20151201000000','g')]
    data = parse(rows)
    check(validate(b'[]','09')==[] and parse([])==[])
    print('empty: PASS')
    a = list(annual('09',data))
    check(list(a[0].values())[2:]==[7,6,3,1,4,1,2,4,2,1,3,2])
    check(a[1]['valid_days']==2 and a[1]['new_days']==1)
    check(dates(data)==dates(data[::-1]))
    print('duplicates, same day, years, old digest, MIME, first in unsorted list: PASS')
    cuts=list(cumulative({'09':data,'10':data}))
    check(len(cuts)==18 and cuts[0]['both']==cuts[0]['new_both']==1)
    check(cuts[1]['both']==3 and cuts[1]['new_both']==2)
    check(cuts[4]['both']==cuts[9]['both']==4)
    check(list(unions({'09':data,'10':data[3:]}))[0]['only09']==1)
    print('intersection, strict morning, repeated boundaries: PASS')
    for shorter in [parse(rows[:3]),parse(rows[:3]+[r('20160101100000','other')])]:
        check(next(cumulative({'09':shorter,'10':shorter}))==cuts[0])
    print('physical cut and changed suffix: PASS')
    for bad in [[r(s)] for s in ['20131231235959','20200101000000','20150230000000','20150101126000']]+[
         [r('20160101000000',u=url+'?x')],[r('20160101000000',u=url.replace('.com/','.com:443/'))],
         [rows[0][1:]],[rows[0]]*10000]:
        try:
            parse(bad)
        except ValueError:
            continue
        raise AssertionError('malformed accepted')
    check(len(parse([r('20140101000000',u=url.replace('.com/','.com:80/')),
          r('20191231235959',u=url.replace('http:','https:'))]))==2)
    print('URL, dates, schema, ceiling: PASS')
    Path('freeze.json').open('x').write(json.dumps(dict(card=PIN,program=digest(Path(__file__).read_bytes()),
        paths=[path(k) for k in FILES],tested=True),indent=2)+'\n')

def run():
    pin=json.loads(Path('freeze.json').read_text())
    check(pin==dict(card=PIN,program=digest(Path(__file__).read_bytes()),
        paths=[path(k) for k in FILES],tested=True))
    batch={}
    with Path('requests.log').open('x') as out:
        for key in FILES:
            con = HTTPSConnection(HOST, timeout=100)
            print(key,'GET',path(key),file=out,flush=True)
            try:
                con.request('GET',path(key),headers={'Accept':'application/json','Connection':'close'})
                res=con.getresponse()
                print(key,res.status,res.getheader('Content-Type'),file=out,flush=True)
                check(res.status==200)
                blob=res.read()
                print(key,len(blob),digest(blob),file=out,flush=True)
                batch[key]=validate(blob,key)
                with Path(key+'.json').open('xb') as f:
                    f.write(blob)
            finally:
                con.close()
    table('years.csv',[r for k in FILES for r in annual(k,batch[k])])
    table('overlap.csv',unions(batch))
    cum=list(cumulative(batch))
    table('mornings.csv',cum)
    table('threshold.csv',[dict(end=end,new_both=r['new_both'],sep=sep,passed=r['new_both']>sep)
        for end,sep in ((2016,8),(2018,16)) for r in cum if r['end']==end and r['cut']==str(end)+'-01-01'])
    print('independent outputs completed')

if __name__=='__main__':
    check(digest(Path('../../sources/S52_A.md').read_bytes())==PIN)
    {'test':test,'run':run}[sys.argv[1]]()

"""Second offline source whitelist. Only observations already usable on Moscow date d."""
from bisect import bisect_right
from datetime import date, timedelta
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET
import csv
import io
import json

HERE=Path(__file__).resolve().parent
RAW=HERE.parents[4]/'data/run/strategy40/sources'
FIRST=date(2015,1,1)
LAST=date(2021,12,30)
DELAY={'ruonia':1,'ust':2,'bls':2}
PINS={
    'ruonia':{
        'ruonia_02.jsonl':'665f6f0bfd7ec1c10b5b1b58ec7702667f1058c6b537c5fcece8b6a3ba0451e2',
        'ruonia_check_01.jsonl':'065018e4d2051e292453c2f53f3e7573aa1fa6bef2b71fe4295204613faf8188',
        'ruonia_02/all.xml':'195453c24f91b868334a79b68afe9c8e89b4682f487ba3181ff875980633864d'},
    'ust':{
        'treasury_01.jsonl':'58160d5625df33a3280dbd29726faafc58a50e6bd80211b326725fece410b447',
        'treasury_check_01.jsonl':'f25e921943b0a3e127fdb453b06de6b9e6b423e381d1e0db12851e4d36f722f9',
        'treasury_01/all.json':'b97389fe9d9e0fcfb7eff30ec7396737ce98dd054af6f48c857eb3dbeb2bb4e4'},
    'bls':{
        'bls01.jsonl':'a98f11152093947362db831c6407db384ec8c89f11624167e76285149cdad539',
        'bls_calendar.csv':'f20d4e5352758203f3658740ec34a55d359b74290ae38ca4f5bbb6a147932f7c'}
}


def need(condition,message):
    if not condition:
        raise ValueError(message)


def spec(family):
    need(type(family) is str and family in PINS,'scope')
    return dict(PINS[family])


def check(day):
    need(type(day) is date and FIRST<=day<=LAST,'day')


def history(family,rows):
    spec(family)
    data=tuple(tuple(r) for r in rows)
    need(data,'empty')
    published=tuple(r[0] for r in data)
    for i,day in enumerate(published):
        check(day)
        need(not i or published[i-1]<day,'publication order')
    delay=timedelta(days=DELAY[family])
    def view(day,extra=False):
        check(day)
        need(type(extra) is bool,'lag type')
        return data[:bisect_right(published,day-delay-timedelta(days=int(extra)))]
    return view


def rates(raw):
    need(b'<!' not in raw and b'\x00' not in raw,'XML')
    table,=ET.fromstring(raw).findall('.//{*}Ruonia')
    rows=[]
    dates=set()
    for rec in table:
        cols={item.tag.split('}')[-1]:item.text for item in rec}
        need(len(cols)==len(rec) and set(cols)<={'D0','DateUpdate','ruo','vol'},'columns')
        d=date.fromisoformat(cols['D0'][:10])
        need(FIRST<=d<=date(2021,12,24) and d not in dates,'reference date')
        dates.add(d)
        if not cols.get('DateUpdate'):
            continue
        p=date.fromisoformat(cols['DateUpdate'][:10])
        check(p)
        rate=Decimal(cols['ruo'])
        vol=Decimal(cols['vol']) if cols.get('vol') else None
        need(p>d and rate.is_finite() and rate>0 and
             (vol is None or vol.is_finite() and vol>0),'rate')
        rows.append((p,d,rate,vol))
    rows.sort()
    need(all(x[1]<y[1] for x,y in zip(rows,rows[1:])),'out of sequence')
    return rows


def auctions(raw):
    rows=[]
    for r in json.loads(raw)['data']:
        p=date.fromisoformat(r['auction_date'])
        check(p)
        term={'3-Year':3,'7-Year':7}[r['security_term']]
        need(FIRST<=date.fromisoformat(r['announcemt_date'])<p<=date(2021,12,28)
             and r['security_type']=='Note' and r['inflation_index_security']=='No','result')
        cover=Decimal(r['bid_to_cover_ratio'])
        amounts=tuple(Decimal(r[k]) for k in ('offering_amt','comp_accepted','primary_dealer_accepted',
                      'direct_bidder_accepted','indirect_bidder_accepted'))
        need(cover.is_finite() and cover>0 and
             all(x.is_finite() and x>0 and x==int(x) for x in amounts) and
             sum(amounts[2:])==amounts[1]<=amounts[0],'dollars')
        rows.append((p,term,cover,*map(int,amounts)))
    return sorted(rows)


def notices(raw):
    # The receipt binds every transition to the announcement in the *previous* bulletin.
    days=[date.fromisoformat(r['day']) for r in csv.DictReader(io.StringIO(raw.decode('utf-8')))]
    for d in days:
        check(d)
    need(all(27<=(b-a).days<=36 for a,b in zip(days,days[1:])),'notice gap')
    return list(zip(days,days[1:]))


def decode(family,files):
    if family=='ruonia':
        rows=rates(files['ruonia_02/all.xml'])
        need(len(rows)==1053 and sum(r[3] is None for r in rows)==3,'rates')
    elif family=='ust':
        rows=auctions(files['treasury_01/all.json'])
        need(len(rows)==167 and sum(r[1]==3 for r in rows)==84,'auctions')
    else:
        need(family=='bls','source')
        rows=notices(files['bls_calendar.csv'])
        need(len(rows)==83,'notices')
    return history(family,rows)


def load(family,gate):
    manifest=spec(family)
    need(gate(dict(manifest)) is True,'active START')
    files={}
    for name,pin in manifest.items():
        path=(RAW if '/' in name else HERE)/name
        need(path.resolve(strict=True)==path and path.is_file() and path.stat().st_nlink==1,'input path')
        raw=path.read_bytes()
        need(sha256(raw).hexdigest()==pin,'hash '+name)
        if name.endswith('.jsonl'):
            need(json.loads(raw.splitlines()[-1])['event']=='PASS','receipt')
        files[name]=raw
    view=decode(family,files)
    need(spec(family)==manifest and gate(dict(manifest)) is True,'closed or changed')
    return view

"""One source per live authorization. Offline only. All dates in the caller's Moscow calendar."""
from bisect import bisect_left
import csv
from datetime import date, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from io import StringIO
from pathlib import Path

HERE=Path(__file__).resolve().parent
RAW=HERE.parents[4]/'data/run/strategy40/sources'
FIRST=date(2015,1,1)
LAST=date(2021,12,30)
FAMILIES=('usd','metals','bank','cbr','fomc','index')
FX={
    'cbr_fx.py':'14a95b4cb1707d21cb55e3fdaa7c3e909ea1deec2da6ba980d76556853bd1ec7',
    'fx_01.jsonl':'5f9374bf72728f2cb2fccb175ab535c27dec6b2e2486dde34bd1c1186f9e2c86',
    'fx_01/all.xml':'dffbf90e31ad7365c979a21f615f12bab0581312936d983af4d07cbafe890e39',
}
PINS={
    'usd':FX,
    'metals':{**FX,
        'cbr_metals.py':'692f4f6ca25851ba574415cf26cc026b407bd5a25ba20ad97cb76998a2326d05',
        'metals_03.jsonl':'c86842fda9526324d49613f3214f4d875b561ac58689cb53809476a1ec5edeb0',
        'metals_03/all.xml':'19f8bf8104e9cf2dc7a73127efef6fc32857f00ba63264b22a691b9ecfc15451'},
    'bank':{
        'cbr_fx.py':FX['cbr_fx.py'],
        'bank_shape.py':'506dc5cded7fa3c33ef6ecb5c98d6b90229f3204ade2664ce77eb7bacb80ab2b',
        'bank.py':'a5f46c5c3e2a3da5377ff1b4270743ad605115cdad58dbce382b87751d95fa85',
        'bank_01.jsonl':'ed63fd6d87509b229732540fedf2d48b63adb5a8f753a1d8b1bb98ecaa72cfb8',
        'bank_01/all.xml':'39a50facfb52ac3736278864ea6b4705ffac3f808c2d28ec6b5a97ecfef671cf'},
    'cbr':{
        'notices_01.jsonl':'9fb6f2de19f02a10b33e453cf5731ef3aa369fe0c8e2b37115403ecd492372a5',
        'cbr_dates_1516.csv':'e445fb0c2a3ba8600ff3d62e14e97a99128ac033efd9c58a545cfbfa14bbf29a',
        'cbr_dates_1718.csv':'0fb50139e64ab7544e59f94c3241aa6db053b00b65f1e64072edc74f256b477d',
        'cbr_dates_1920.csv':'88bb521481b5b55963c2f71f9a9daa4858095f4cb6dcfffc4d858242fa5735cb',
        'cbr_dates_edges.csv':'f582b6d78c0b6e0e40ed28ef4949682561a0544bb433bf33c8b5f5f69bc5071b'},
    'fomc':{'fomc.csv':'52957f8d76c7ad53f87a8c0a7a89d5980f20e35c4d682cdac1dc0bf0857056ca'},
    'index':{'index_notice.csv':'b940fecefbe36f313c07f39845f41983422d549edc32340e734419791bda13d9'},
}


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def spec(family):
    need(type(family) is str and family in FAMILIES,'family')
    return dict(PINS[family])


def check_day(day):
    need(type(day) is date and FIRST<=day<=LAST,'Moscow date outside development')


def levels(rows,bank=False):
    data=tuple(tuple(r) for r in rows)
    need(data and type(bank) is bool,'rows')
    width=len(data[0])
    need(width==3 if bank else width in (2,6),'fields')
    days=tuple(row[0] for row in data)
    reject=[]
    strict=[]
    for i,r in enumerate(data):
        d=r[0]
        check_day(d)
        need((not i or d>days[i-1]) and len(r)==width,'order')
        need(all(type(v) is Decimal and v.is_finite() and v>=0 for v in r[1:]),'level')
        need(r[1]>0 and (r[1]>=r[2] if bank else all(v>0 for v in r[1:])), 'range')
        reject.append(int(bank and (d.day==1 or d.weekday()>=5)))
        strict.append(int(bank and (reject[-1] or not i or d.month!=days[i-1].month)))
    def view(day,n=2,extra=False):
        check_day(day)
        need(type(n) is int and n>0 and type(extra) is bool,'arguments')
        end=bisect_left(days,day)
        if end<n or any((strict if extra else reject)[end-n:end]):
            return ()
        return data[end-n:end]
    return view


def events(rows,lag=1):
    data=tuple(sorted(rows))
    need(type(lag) is int and lag in (1,2),'publication lag')
    dates=tuple(r[0] for r in data)
    need(data and all(type(d) is date and date(2014,1,1)<=d<=LAST for d in dates),'announcements')
    def view(day):
        check_day(day)
        return data[:bisect_left(dates,day-timedelta(days=lag-1))]
    return view


def calendar(family,files):
    def records(key):
        return csv.DictReader(StringIO(files[key].decode('utf-8')))
    d=date.fromisoformat
    if family=='cbr':
        rows=[(d(r['published_day']),d(r['next_day'])) for f in files if f.endswith('.csv') for r in records(f)]
    elif family=='fomc':
        rows=[(d(r['published_day']),d(r['start_day']),d(r['end_day'])) for r in records('fomc.csv')]
    else:
        need(family=='index','unexpected calendar')
        # Include every quarterly notice, irrespective of later repeat notices or other corporate changes.
        def names(s):
            return tuple(s.split('|')) if s else ()
        rows=[(datetime.fromisoformat(r['published_local']).date(),d(r['effective_date']),
               names(r['added']),names(r['removed'])) for r in records('index_notice.csv')
              if r['kind'] in ('change','unchanged')]
    need(len(rows)==len(set(r[1] for r in rows))==(28 if family=='index' else 56),'calendar coverage')
    need(all(r[0]<r[1] and FIRST<=r[1]<=LAST for r in rows),'notice interval')
    return events(rows,lag=2 if family=='fomc' else 1)


def decode(family,files):
    if family=='bank':
        import bank
        need(Path(bank.__file__).resolve()==HERE/'bank.py','module')
        return levels(bank.parse(files['bank_01/all.xml'],FIRST,LAST),bank=True)
    if family in ('cbr','fomc','index'):
        return calendar(family,files)
    import cbr_fx
    need(Path(cbr_fx.__file__).resolve()==HERE/'cbr_fx.py','module')
    fx=cbr_fx.decode(files['fx_01/all.xml'],FIRST,LAST)
    if family=='usd':
        return levels(fx)
    import cbr_metals
    need(family=='metals' and Path(cbr_metals.__file__).resolve()==HERE/'cbr_metals.py','module')
    metal=cbr_metals.decode(files['metals_03/all.xml'],FIRST,LAST)
    need(len(metal)==4*len(fx),'shared dates')
    return levels([(d,v,*(metal[d,c] for c in '1234')) for d,v in fx])


def load(family,gate):
    """The strategy checks its own active START record, code, scope and pins in gate(spec)."""
    manifest=spec(family)
    need(gate(dict(manifest)) is True,'active START')
    files={}
    for key,pin in manifest.items():
        path=(RAW if key.endswith('.xml') else HERE)/key
        need(path.resolve()==path and path.is_file(),'input path')
        raw=path.read_bytes()
        need(sha256(raw).hexdigest()==pin,key)
        files[key]=raw
    view=decode(family,files)
    need(spec(family)==manifest and gate(dict(manifest)) is True,'START closed or changed')
    return view

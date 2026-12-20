"""One audit of six explicitly dated CFTC market inventories. No model or target."""
from csv import reader
from datetime import date
from io import BytesIO, StringIO
import re
from urllib.request import build_opener, Request
from zipfile import ZipFile

from bank_shape import digest, write
from cbr_fx import HERE, ROOT, need, NoRedirect

YEARS=tuple(range(2015,2021))
MARKETS=('067651','085692','088691')
LIMIT=3_000_000


def link(year):
    need(type(year) is int and year in YEARS,'scope')
    return 'https://www.cftc.gov/files/dea/history/fut_disagg_txt_%s.zip'%year


def fetch(year):
    url=link(year)
    with build_opener(NoRedirect).open(Request(url,headers={'Accept':'application/zip'}),timeout=30) as f:
        need(f.geturl()==url and f.status==200,'route')
        data=f.read(LIMIT+1)
        need(0<len(data)<=LIMIT and len(data)==int(f.headers.get('Content-Length',len(data))),'length')
        return data,f.headers.get('Last-Modified')


def decode(raw):
    need(0<len(raw)<=LIMIT,'wire')
    with ZipFile(BytesIO(raw)) as z:
        need(len(z.infolist())==1,'one file')
        info=z.infolist()[0]
        need(re.fullmatch(r'[a-zA-Z0-9 _.-]+\.(?:txt|csv)',info.filename,re.I) and
             0<info.file_size<=40_000_000 and not info.flag_bits&1,'structure')
        content=z.read(info)
        need(len(content)==info.file_size and b'\x00' not in content,'size')
        return info.filename,content


def audit(content,year):
    link(year)
    rd=reader(StringIO(content.decode('latin1')),skipinitialspace=True,strict=True)
    names=next(rd)
    need(130<=len(names)<=250,'width')
    need(names[0].lower().startswith('market_and_exchange') and
         'date' in names[2].lower() and 'market_code' in names[3].lower(),'key fields')
    calendar=set()
    ids={code:{} for code in MARKETS}
    count=0
    for row in rd:
        need(len(row)==len(names),'columns')
        d=date.fromisoformat(row[2].strip())
        need(d.year==year,'year')
        calendar.add(d.isoformat())
        code=row[3].strip()
        count+=1
        if code in ids:
            need(d.isoformat() not in ids[code] and row[0].strip(),'duplicate or missing')
            ids[code][d.isoformat()]=row[0].strip()
    need(49<=len(calendar)<=54,'reports')
    facts={c:dict(names=sorted(set(g.values())),n=len(g),missing=sorted(calendar-g.keys()))
           for c,g in ids.items()}
    return names,dict(dates=sorted(calendar),rows=count,markets=facts)


def run():
    base=ROOT/'cot_inventory_01'
    need(not base.exists() and base.resolve()==base,'path')
    def pins():
        return {key:digest((HERE/key).read_bytes()) for key in
                ['COT_ARCHIVE.md','cot_inventory.py','bank_shape.py','cbr_fx.py']}
    before=pins()
    with (HERE/'cot_inventory_01.jsonl').open('x') as out:
        write(out,'START',code=before,years=YEARS,markets=MARKETS)
        try:
            base.mkdir()
            seen=set()
            for year in YEARS:
                write(out,'REQUEST',year=year,address=link(year))
                data,modified=fetch(year)
                path=base/f'{year}.zip'
                with path.open('xb') as f:
                    f.write(data)
                write(out,'RECEIVED',year=year,sha=digest(data),size=len(data),modified=modified)
                name,body=decode(data)
                write(out,'MEMBER',year=year,name=name,sha=digest(body),size=len(body))
                headers=body.splitlines()[0]
                key=digest(headers)
                if key not in seen:
                    write(out,'FIELDS',year=year,key=key,headers=headers.decode('latin1'))
                    seen.add(key)
                names,inventory=audit(body,year)
                write(out,'INVENTORY',year=year,key=key,width=len(names),**inventory)
            need(before==pins(),'source drift')
            write(out,'PASS',years=len(YEARS),schemas=len(seen))
        except BaseException as e:
            write(out,'STOP',reason=repr(e)[:200])
            raise


if __name__=='__main__':
    run()

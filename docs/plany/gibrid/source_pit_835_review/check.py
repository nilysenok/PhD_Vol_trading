"""Independent offline VVIX CDX/body audit. Does not fetch or read forecast losses."""
from pathlib import Path
import base64,csv,hashlib,io,json,math
from datetime import datetime,timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse

PARENT=Path(__file__).resolve().parents[1]
SRC=PARENT/'source_pit_835'
OUT=Path(__file__).resolve().parent


def inspect(body,meta,cdx):
    stamp,original,status,mime,digest=cdx
    capture=datetime.strptime(stamp,'%Y%m%d%H%M%S').replace(tzinfo=timezone.utc)
    host=urlparse(original).hostname
    assert host=='www.cboe.com',host
    assert urlparse(original).path.lower()=='/publish/scheduledtask/mktdata/datahouse/vvixtimeseries.csv'
    assert status=='200'
    sha1=base64.b32encode(hashlib.sha1(body).digest()).decode().rstrip('=')
    sha256=hashlib.sha256(body).hexdigest()
    assert sha1==digest,(stamp,sha1,digest)
    assert meta['capture_utc']==stamp
    assert meta['original']==original
    assert meta['bytes']==len(body)
    assert meta['sha256']==sha256
    assert meta['body_sha1']==sha1 and meta['cdx_sha1']==digest
    expected=f'https://web.archive.org/web/{stamp}id_/{original}'
    assert meta['url']==expected and meta['final_url']==expected
    headers={k.lower():v for k,v in meta.get('headers',{}).items()}
    if headers:assert parsedate_to_datetime(headers['memento-datetime'])==capture
    if 'x-archive-orig-date' in headers:
        assert parsedate_to_datetime(headers['x-archive-orig-date'])==capture
    lines=list(csv.reader(io.StringIO(body.decode('utf-8-sig'))))
    start=[i for i,row in enumerate(lines) if row==['Date','VVIX']]
    assert len(start)==1
    table=[]
    for row in lines[start[0]+1:]:
        if not row or all(not a.strip() for a in row):continue
        assert len(row)==2,(stamp,row)
        day=datetime.strptime(row[0],'%m/%d/%Y').date()
        value=None if not row[1].strip() else float(row[1])
        assert value is None or (math.isfinite(value) and value>0)
        table.append((day,value))
    assert table
    dates=[d for d,v in table]
    assert len(set(dates))==len(dates)
    assert all(a<b for a,b in zip(dates,dates[1:]))
    assert dates[-1]<=capture.date()
    return dict(capture_utc=capture.isoformat(),original=original,bytes=len(body),
                sha1=sha1,sha256=sha256,rows=len(table),first_date=str(dates[0]),
                last_date=str(dates[-1]),missing_dates=[str(d) for d,v in table if v is None],
                known_no_later_than=capture.isoformat(),
                first_publication_proven=False,memento_header_checked=bool(headers)),dict(table)


def main():
    cdx=json.loads((SRC/'cdx_0.txt').read_text())
    assert cdx[0]==['timestamp','original','statuscode','mimetype','digest']
    index={row[0]:row for row in cdx[1:]}
    assert len(index)==14
    meta=json.loads((SRC/'replay.json').read_text())
    result,_=inspect((SRC/'replay_first.csv').read_bytes(),meta,index[meta['capture_utc']])
    report=dict(cdx_captures=len(index),checked_bodies=1,first=result,passed=True,
                source_admission='OPEN: methodology/as-of/coverage not yet checked')
    (OUT/'validation_first.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()

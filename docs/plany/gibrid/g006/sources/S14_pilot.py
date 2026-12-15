"""S14-M. Two exact expired futures filenames. No quote output."""
import csv
from datetime import datetime, date
import io
import hashlib
import json
from pathlib import Path
import re
import time
import requests

PILOT=('2019-01-16','2019-02-13')
BASE='https://cdn.cboe.com/api/global/us_futures/market_statistics/historical_data/VX/VX_'

def parse_date(s):
    for fmt in ('%m/%d/%Y','%m/%d/%y','%Y-%m-%d'):
        try:
            return datetime.strptime(s.strip(),fmt).date()
        except ValueError:
            pass
    raise ValueError('unresolved date')

def inspect(blob,expiry,result):
    records=csv.reader(io.StringIO(blob.decode('utf-8-sig')))
    header=[s.strip() for s in next(records)]
    fields=[s.lower().replace(" ","") for s in header]
    if not {'tradedate','settle'}.issubset(fields):
        result.update(status="unknown_format")
        return set()
    result.update(columns=header)
    j=fields.index('tradedate')
    k=fields.index('settle')
    rows=[r for r in records if r]
    if not rows or any(len(r)!=len(fields) for r in rows):
        result.update(status="empty_or_shape")
        return set()
    dates=[parse_date(r[j]) for r in rows]
    if min(dates)<date(2014,1,1) or max(dates)>date.fromisoformat(expiry):
        result.update(status="out_of_scope")
        return set()
    result.update(status="historical",first=min(dates).isoformat(),last=max(dates).isoformat(),
                  rows=len(rows),duplicate_dates=len(rows)-len(set(dates)),
                  empty_settle=sum(not r[k].strip() for r in rows),
                  malformed_settle=sum(bool(r[k].strip()) and not re.fullmatch(r'[-+]?\d+(?:\.\d+)?',r[k].strip()) for r in rows))
    if "futures" in fields:
        ids={r[fields.index("futures")].strip() for r in rows}
        result.update(identifiers=sorted(s for s in ids if re.fullmatch(r'VX[ /_-]?[A-Z]\d{1,2}',s)),identifier_count=len(ids))
    return set(dates)

def main():
    report=[]
    previous=set()
    with Path('S14_pilot.json').open('x') as out:
        for expiry in PILOT:
            url=BASE+expiry+'.csv'
            info={'expiry_candidate':expiry,'url':url}
            report.append(info)
            try:
                with requests.get(url,timeout=18,allow_redirects=False) as response:
                    info['http']=response.status_code
                    if response.status_code!=200:
                        info.update(status='stop_http')
                        break
                    data=response.content
                    info.update(size=len(data),sha256=hashlib.sha256(data).hexdigest(),
                                content_type=response.headers.get('Content-Type'),
                                last_modified=response.headers.get('Last-Modified'))
                    current=inspect(data,expiry,info)
                    if not current:
                        break
                    if previous:
                        info['common_trade_dates']=len(previous & current)
                    previous=current
            except Exception as exc:
                info.update(status='stop_error',exception=type(exc).__name__)
                break
            time.sleep(1)
        json.dump(report,out,indent=2)
        out.write('\n')

if __name__=='__main__':
    main()

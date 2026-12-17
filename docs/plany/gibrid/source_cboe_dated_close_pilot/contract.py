"""Fixed canonical-close metadata pilot. Price columns are always opaque bytes."""
from datetime import date
from hashlib import sha256
import re
from io import BytesIO

SERIES=('VIX','VIX3M')
HEADER=b'DATE,OPEN,HIGH,LOW,CLOSE'
START,END=date(2014,1,1),date(2018,12,31)
BODY_CAP=1000000
TOTAL_CAP=2*(BODY_CAP+1)


class Stop(RuntimeError):pass


def need(condition,message):
    if not condition:raise Stop(message)


def url(series):
    need(series in SERIES,'unknown source series')
    return 'https://cdn-api.cboe.com/api/global/us_indices/daily_prices/'+series+'_History.csv'


def metadata(series,response):
    need(series in SERIES,'fixed source pair')
    need(response.get('requested_url')==url(series) and response.get('final_url')==url(series),'exact official request/final URL')
    need(response.get('status')==200 and response.get('error') is None,'HTTP/error')
    body=response['body'];headers={k.lower():v for k,v in response['headers'].items()}
    need(len(body)<=BODY_CAP,'CSV artifact cap')
    content=headers.get('content-type','').split(';',1)[0].strip().lower()
    need(content in ('text/csv','application/csv','text/plain','application/octet-stream'),'CSV artifact content type')
    need(headers.get('content-encoding','identity').lower() in ('','identity'),'unrequested compression')
    length=headers.get('content-length')
    need(length is None or (length.isdigit() and int(length)==len(body)),'incomplete Content-Length')
    first,separator,rest=body.partition(b'\n')
    head=first.rstrip(b'\r')
    if head.startswith(b'\xef\xbb\xbf'):head=head[3:]
    need(separator and head==HEADER,'strict candidate OHLC header')
    dates=[];previous=None;offset=len(first)+1;tail=None;prehistory=0
    stream=BytesIO(rest)
    while True:
        line=stream.readline()
        if not line:break
        raw=line.rstrip(b'\r\n')
        if not raw:offset+=len(line);continue
        boundary=raw.find(b',');need(boundary>=0,'date delimiter')
        field=raw[:boundary]
        need(re.fullmatch(rb'\d{2}/\d{2}/\d{4}',field) is not None,'strict candidate date field')
        month,day,year=(int(v) for v in field.split(b'/'))
        observed=date(year,month,day)
        need(previous is None or observed>previous,'date order/duplicates before protected tail')
        # Do not inspect/decode any price field on this line or any later row.
        if observed>END:tail=body[offset:];break
        previous=observed
        opaque=raw[boundary+1:]
        need(opaque.count(b',')==3,'prefix row width')  # structure only, no price tokens
        if observed>=START:dates.append(observed.isoformat())
        else:prehistory+=1
        offset+=len(line)
    need(dates and {d[:4] for d in dates}=={'2014','2015','2016','2017','2018'},'nonempty DEV date coverage each year')
    return dict(passed=True,series=series,source_scope='CBOE_CANONICAL_DATED_CLOSE_REPLAY_V1',
        header=HEADER.decode().split(','),date_format='MM/DD/YYYY',prefix=[str(START),str(END)],
        DEV_dates=dates,DEV_rows=len(dates),pre2014_date_rows=prehistory,
        protected_tail_present=tail is not None,protected_tail_bytes=len(tail) if tail is not None else 0,
        protected_tail_sha256=sha256(tail).hexdigest() if tail is not None else None,
        later_rows_not_parsed=True,price_columns_decoded=False,source_value_conversions=0,
        first_print_certified=False,canonical_EOD_may_revise=True,
        source_model_admission=False,predictor_admission=False)

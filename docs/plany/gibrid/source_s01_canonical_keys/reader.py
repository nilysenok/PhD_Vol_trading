"""Standalone date/ticker projection only; never imports numerical S01 helpers."""
from datetime import date,datetime,time,timedelta
from hashlib import sha256
import json
COLUMNS=['date','ticker']
START='2014-01-01'
ENDS={'full':'2016-12-31','T2019':'2018-12-31'}
class Stop(ValueError):pass

def need(ok,reason):
    if not ok:raise Stop(reason)
def key_rows(table,names,start,end):
    need(table.column_names==COLUMNS,'STOP_UNEXPECTED_PROJECTED_COLUMNS')
    rows=table.to_pylist();out=[];seen=set()
    for item in rows:
        d=item['date'];name=item['ticker']
        if isinstance(d,datetime):
            need(d.tzinfo is None and d==datetime.combine(d.date(),time.min),'STOP_NONCANONICAL_DATE_CLOCK');d=d.date()
        need(isinstance(d,date) and isinstance(name,str),'STOP_NULL_OR_INVALID_KEY')
        need(start<=str(d)<=end and name in names,'STOP_KEY_OUTSIDE_SCOPE')
        key=(str(d),name);need(key not in seen,'STOP_DUPLICATE_KEY');seen.add(key);out.append(key)
    need({n for _,n in out}==set(names),'STOP_FIXED17_PREFIX_UNIVERSE')
    return tuple(sorted(out))
def project(path,branch,names,read_table=None):
    need(branch in ENDS,'STOP_DEV_ENDPOINT');need(isinstance(names,tuple) and len(names)==len(set(names))==17,'STOP_FIXED17_SCHEMA')
    end=ENDS[branch]
    if read_table is None:
        import pyarrow.parquet as pq
        read_table=pq.read_table
    table=read_table(path,columns=COLUMNS,filters=[('date','>=',datetime.fromisoformat(START)),('date','<',datetime.fromisoformat(end)+timedelta(days=1))])
    return key_rows(table,names,START,end)
def payload(rows):return ''.join(d+','+n+'\n' for d,n in rows).encode()
def summary(rows):
    by_name={n:sum(t==n for _,t in rows) for n in sorted({n for _,n in rows})}
    return dict(rows=len(rows),keys_sha256=sha256(payload(rows)).hexdigest(),first_stored_date=min(d for d,_ in rows),
        last_stored_date=max(d for d,_ in rows),rows_by_name=by_name)

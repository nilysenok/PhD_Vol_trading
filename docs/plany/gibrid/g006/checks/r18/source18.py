"""Closed early reader. Import and synthetic work never invoke historical inputs."""
from pathlib import Path
import json,hashlib
from composition import NAMES

HERE=Path(__file__).resolve().parent
G006=HERE.parents[1]
REPO=G006.parents[3]
RAW=REPO.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'

def permit():
    p=HERE/'HISTORY_PERMISSION.json'
    if not p.exists():raise PermissionError('R18 separate historical signal required')
    v=json.loads(p.read_text())
    if v.get('card_commit')!='4cb8c60a4'or not v.get('prepare'):raise PermissionError('R18 source permission')
    expected='dbe2dc85df1204e603215526fa42e6094eff556eabd152fdb3baceefba126a88'
    if v.get('source_lock_sha256')!=expected or hashlib.sha256((HERE/'R18_SOURCE_LOCK.json').read_bytes()).hexdigest()!=expected:raise PermissionError('R18 source lock SHA')

def read_before(c):
    permit()
    import pandas as pd
    end=pd.Timestamp(c)
    if not pd.Timestamp('2014-01-01')<end<=pd.Timestamp('2019-01-01'):raise PermissionError('early prefixes only')
    data=pd.read_parquet(RAW,columns=['ticker','date','rv','jump'],filters=[('date','>=',pd.Timestamp('2014-01-01')),('date','<',end),('ticker','in',list(NAMES))])
    if not(data.date<end).all()or data.duplicated(['ticker','date']).any():raise ValueError('prefix/key violation')
    return data.sort_values(['ticker','date']).reset_index(drop=True)

def independent_teacher(cut):
    permit()
    # Deliberately lazy: the old R17 permit cannot authorize a new R18 read.
    import sys
    old=G006/'checks/r17';sys.path.insert(0,str(old))
    from source import Teacher
    return Teacher(cut)


def scan_prefix(year):
    """Separate locked SHA scanner; never returns a frame for fitting."""
    permit()
    if year not in (2016,2018):raise PermissionError('R18 two prefix years only')
    import hashlib,pandas as pd
    expected=json.loads((HERE/'PUBLISHED_SOURCE_METADATA.json').read_text())['source_sha'][str(year)]
    data=pd.read_parquet(RAW,columns=['ticker','date','rv','jump','bv'],filters=[
        ('date','>=',pd.Timestamp('2014-01-01')),('date','<',pd.Timestamp(year+1,1,1)),('ticker','in',list(NAMES))])
    if data.duplicated(['ticker','date']).any():raise ValueError('duplicate SHA source keys')
    data=data.sort_values(['ticker','date']).reset_index(drop=True);result=[]
    for name in NAMES:
        part=data.loc[data.ticker==name,['ticker','date','rv','jump','bv']]
        got=hashlib.sha256(pd.util.hash_pandas_object(part,index=False).to_numpy().tobytes()).hexdigest()
        if got!=expected[name]:raise ValueError('STOP_INPUT S01 SHA '+str(year)+' '+name)
        result.append(dict(year=year,ticker=name,sha256=got))
    return result

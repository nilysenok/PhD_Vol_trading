"""Independent S16 inventory. Does not read the author's implementation.
No archive may be materialized before synthetic tests and explicit --approved.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
PEER=ROOT.parents[2].parent/'PhD_Vol_trading_gl3v_xgb'
# Explicit closed allowlists: no directory walking, alternative files or web.
ENDS=('2016-12-31','2018-12-31','2019-12-31','2025-12-31','2026-02-03')
INSTRUMENTS=('CNYRUB_TOM','RGBI','IMOEX')
COLS=('begin','end','close')
START='2014-01-01'

def stop_date(end):
    assert end in ENDS
    return (pd.Timestamp(end)+pd.Timedelta(days=1)).strftime('%Y-%m-%d')

def read_prefix(path,end,reader=pq.read_table):
    stop=stop_date(end)
    # Push both boundaries of both endpoints into parquet, before to_pandas.
    raw=reader(path,columns=list(COLS),filters=[('begin','>=',START),('end','>=',START),('begin','<',stop),('end','<',stop)]).to_pandas()
    assert list(raw.columns)==list(COLS)
    return raw

def normalized_sha(raw):
    assert list(raw.columns)==list(COLS)
    # Raw pandas types and source row order, as in the admitted 441 manifest.
    values=pd.util.hash_pandas_object(raw,index=False).to_numpy(dtype='<u8')
    return hashlib.sha256(values.tobytes(order='C')).hexdigest()

def timestamps(raw,end):
    begin=pd.DatetimeIndex(pd.to_datetime(raw.begin,errors='raise'))
    finish=pd.DatetimeIndex(pd.to_datetime(raw.end,errors='raise'))
    assert begin.tz is None and finish.tz is None,'Archive Moscow wall clock required'
    assert not begin.hasnans and not finish.hasnans
    stop=pd.Timestamp(stop_date(end));lower=pd.Timestamp(START)
    assert ((begin>=lower)&(finish>=lower)&(begin<stop)&(finish<stop)).all()
    assert begin.is_unique,'Duplicate interval beginning'
    assert (finish>=begin).all() and (finish.normalize()==begin.normalize()).all()
    close=raw.close.to_numpy(dtype=float)
    assert np.isfinite(close).all() and (close>0).all()
    return begin,finish,close

def grid(raw,end):
    begin,finish,close=timestamps(raw,end)
    origin=begin.normalize()+pd.Timedelta(hours=10)
    duration=(begin-origin).asi8
    unit=600_000_000_000
    slot=duration//unit
    exact=(duration%unit)==0
    eligible=exact&(slot>=0)&(slot<=50)&(finish<begin+pd.Timedelta(minutes=10))
    out=pd.DataFrame(dict(date=begin.normalize()[eligible],slot=slot[eligible].astype('int64'),close=close[eligible]))
    out=out.sort_values(['date','slot'],kind='stable').reset_index(drop=True)
    assert not out.duplicated(['date','slot']).any()
    return out

def grid_sha(g):
    digest=hashlib.sha256()
    for row in g.itertuples(index=False):
        digest.update((f'{row.date:%Y-%m-%d}|{int(row.slot)}|{float(row.close).hex()}\n').encode('utf-8'))
    return digest.hexdigest()

def wide(g):
    if len(g)==0:return pd.DataFrame(columns=range(51),index=pd.DatetimeIndex([],name='date'),dtype=float)
    return g.pivot(index='date',columns='slot',values='close').reindex(columns=range(51)).sort_index()

def market_summary(raw,g,end,instrument):
    w=wide(g);values=w.to_numpy(float);present=np.isfinite(values)
    adjacent=present[:,:-1]&present[:,1:]
    full=present.all(1);dates=w.index[full]
    return dict(end=end,instrument=instrument,raw_rows=len(raw),sha256_normalized=normalized_sha(raw),slots=len(g),days=len(w),full_days=int(full.sum()),first_full='' if len(dates)==0 else dates.min().strftime('%Y-%m-%d'),last_full='' if len(dates)==0 else dates.max().strftime('%Y-%m-%d'),adjacent=int(adjacent.sum()),equal=int(((values[:,:-1]==values[:,1:])&adjacent).sum()),grid_sha256=grid_sha(g))

def common_summary(grids,end):
    dates=pd.DatetimeIndex(sorted(set().union(*(set(g.date) for g in grids))))
    mask=np.ones((len(dates),51),bool)
    for g in grids:mask &= np.isfinite(wide(g).reindex(dates).to_numpy(float))
    full=mask.all(1);complete=dates[full]
    counts=(mask[:,:-1]&mask[:,1:]).sum(1)
    result=dict(end=end,days=len(dates),full_days=int(full.sum()),first_full='' if len(complete)==0 else complete.min().strftime('%Y-%m-%d'),last_full='' if len(complete)==0 else complete.max().strftime('%Y-%m-%d'))
    hist=np.bincount(counts,minlength=51)
    assert len(hist)==51 and int(hist.sum())==len(dates) and int(hist[50])==int(full.sum())
    return result,[dict(end=end,intervals=i,days=int(v)) for i,v in enumerate(hist)]

def nested(old,new,end):
    begin=pd.to_datetime(new.begin);finish=pd.to_datetime(new.end);stop=pd.Timestamp(stop_date(end))
    subset=new.loc[(begin>=START)&(finish>=START)&(begin<stop)&(finish<stop)].reset_index(drop=True)
    pd.testing.assert_frame_equal(old.reset_index(drop=True),subset,check_exact=True)

def run(approved=False):
    assert approved,'Synthetic pass and parent admission required'
    assert Path.cwd().resolve()==ROOT.parents[2]
    assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='gl3-v-gibrid'
    card=ROOT/'g006/sources/S16_CARD.md'
    pinned=subprocess.check_output(['git','show','5366ce7f6:'+str(card.relative_to(ROOT.parents[2]))])
    assert card.read_bytes()==pinned
    prior=pd.read_csv(ROOT/'proverka/FACTORS441_INPUT_AUDIT.csv').set_index(['period','kind'])
    late={'2019-12-31':'T2019','2025-12-31':'full','2026-02-03':'extended'}
    sources=[];commons=[];frequency=[];nesting=[];previous={}
    for end in ENDS:
        all_grid=[]
        for instrument in INSTRUMENTS:
            path=PEER/'moex_discovery/data/dataset_final/02_external/candles_10m'/(instrument+'.parquet')
            raw=read_prefix(path,end)
            digest=normalized_sha(raw)
            g=grid(raw,end)
            if end in late:
                ref=prior.loc[(late[end],instrument)]
                assert len(raw)==ref.raw_rows and digest==ref.sha256_normalized,(end,instrument,'Prior SHA mismatch')
            if instrument in previous:
                old_end,old_raw,old_grid=previous[instrument]
                nested(old_raw,raw,old_end)
                pd.testing.assert_frame_equal(old_grid,g[g.date<=old_end].reset_index(drop=True),check_exact=True)
                nesting.append(dict(instrument=instrument,previous_end=old_end,end=end,raw_rows=len(old_raw),slots=len(old_grid),status='PASS'))
            previous[instrument]=(end,raw,g)
            sources.append(market_summary(raw,g,end,instrument));all_grid.append(g)
            print('S16 independent',end,instrument,len(raw),len(g),flush=True)
        c,f=common_summary(all_grid,end);commons.append(c);frequency.extend(f)
    for name,rows in [('sources',sources),('common',commons),('frequency',frequency),('nesting',nesting)]:
        pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False,mode='x')
    snapshot={}
    for name in ('sources','common','frequency','nesting'):
        file=OUT/f'{name}.csv';snapshot[file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
    snapshot['card_sha256']=hashlib.sha256(pinned).hexdigest()
    snapshot['code_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    snapshot['forecast_openings']=0;snapshot['status']='FROZEN_BEFORE_COMPARISON'
    (OUT/'FROZEN.json').write_text(json.dumps(snapshot,indent=2)+'\n')
    print('PASS independent inventory frozen; no author tables opened',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--approved',action='store_true');run(parser.parse_args().approved)

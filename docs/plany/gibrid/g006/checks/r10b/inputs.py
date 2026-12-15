"""Independent card-limited reader. No reads at import; explicit authorized=True required."""
import csv
import hashlib
import io
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from certificate_io import NAMES
HERE=Path(__file__).resolve().parent
DOC=HERE.parents[2];PROJECT=DOC.parents[2]
RES=DOC/'g006/reserve';DATA=PROJECT/'data/regen/gl3v_gibrid'
PEER=PROJECT.parent/'PhD_Vol_trading_gl3v_xgb'
RV=PEER/'data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
BARS=PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'
PREFIX_SHA='71bbd0acf16fd2126d45a5dc49c3e55e82143ac5e2a34c8a935e045fbf8e1ebc'
CARD_COMMIT='5901207a5';INVENTORY_COMMIT='c6b68beac'


def digest(a):return hashlib.sha256(np.ascontiguousarray(a,dtype='<f8').tobytes()).hexdigest()
def frame_digest(frame):return hashlib.sha256(pd.util.hash_pandas_object(frame,index=False).to_numpy(np.uint64).tobytes()).hexdigest()

def git(*args):return subprocess.check_output(['git',*args],cwd=PROJECT)

def check_workspace():
    assert PROJECT.name=='PhD_Vol_trading_gl3v_gibrid'
    assert git('branch','--show-current').decode().strip()=='gl3-v-gibrid'
    path='docs/plany/gibrid/g006/reserve/R10B.md'
    assert git('show',f'{CARD_COMMIT}:{path}')==(PROJECT/path).read_bytes(),'Card changed; stop for separate authorization'


def limited(path,columns,date,end='2019-12-31'):
    # Predicate and projection are passed to Arrow BEFORE materialization.
    source=ds.dataset(path,format='parquet')
    start=pd.Timestamp('2014-01-01').to_pydatetime();stop=(pd.Timestamp(end)+pd.Timedelta(days=1)).to_pydatetime()
    where=(ds.field(date)>=start)&(ds.field(date)<stop)
    out=source.to_table(columns=list(columns),filter=where).to_pandas()
    out[date]=pd.to_datetime(out[date]).astype('datetime64[ns]')
    assert out[date].ge(start).all() and out[date].lt(stop).all()
    return out


def read_inputs(*,authorized=False):
    assert authorized,'Separate R10B signal required; no file is opened before this assertion'
    check_workspace();manifest=[]
    frames=[]
    for suffix in ['inventory.csv','r1/roster.csv']:
        path=RES/suffix;blob=path.read_bytes();relative=path.relative_to(PROJECT)
        assert blob==git('show',f'{INVENTORY_COMMIT}:{relative}'),f'Frozen metadata changed: {suffix}'
        manifest.append(dict(source=str(relative),sha256=hashlib.sha256(blob).hexdigest(),kind='frozen_metadata'))
        frames.append(pd.read_csv(io.BytesIO(blob),dtype=str,keep_default_na=False))
    inv,roster=frames
    assert len(inv)==len(roster)==1053 and not inv.duplicated(['n','pravilo']).any() and not inv.pravilo.duplicated().any()
    assert inv[['n','pravilo','family']].equals(roster[['n','pravilo','family']])
    predictions=[];base=None
    for j,row in enumerate(inv.itertuples()):
        n=int(row.n);path=DATA/f'krug_{n}/{row.pravilo}_T2019_h22.parquet'
        frame=pd.read_parquet(path,columns=['ticker','date','tp','rv',row.pravilo])
        frame['ticker']=frame.ticker.astype(str)
        for c in ['date','tp']:frame[c]=pd.to_datetime(frame[c]).astype('datetime64[ns]')
        frame=frame.sort_values(['ticker','date','tp']).reset_index(drop=True)
        assert len(frame)==4284 and frame.date.dt.year.eq(2019).all() and frame.tp.gt(frame.date).all()
        assert not frame.duplicated(['ticker','date']).any()
        assert set(frame.ticker)==set(NAMES) and frame.groupby('ticker').size().eq(252).all()
        keys=frame[['ticker','date','tp','rv']]
        if base is None:base=keys.copy()
        else:pd.testing.assert_frame_equal(base,keys,check_exact=True)
        f=frame[row.pravilo].to_numpy(dtype=np.float64)
        assert np.isfinite(f).all() and (f>0).all()
        sha=digest(f);assert sha==roster.digest.iloc[j],f'R1 digest {row.pravilo}'
        predictions.append(f);manifest.append(dict(source=str(path.relative_to(PROJECT)),sha256=sha,rows=len(f),position=j,kind='forecast'))
    F=np.column_stack(predictions).astype('<f8',copy=False);y=base.rv.to_numpy(dtype=np.float64)
    assert np.isfinite(y).all() and (y>0).all() and F.shape==(4284,1053)
    matrix=pd.read_csv(RES/'r9/out/matrix.csv',dtype=str);row=matrix[matrix.decoder.eq('index')]
    assert len(row)==1 and int(row.rows.iloc[0])==4284 and int(row.cols.iloc[0])==1053
    assert digest(F)==row.forecast_sha.iloc[0]
    manifest.append(dict(source='matrix:forecast_sha/index',sha256=digest(F),rows=len(F),cols=F.shape[1],kind='matrix'))
    s=limited(RV,['ticker','date','rv'],'date').sort_values(['ticker','date']).reset_index(drop=True)
    s['ticker']=s.ticker.astype(str);s['rv']=s.rv.astype(np.float64)
    assert not s.duplicated(['ticker','date']).any() and set(s.ticker)==set(NAMES)
    assert np.isfinite(s.rv).all() and s.rv.ge(0).all()
    old=s[s.date.le('2018-12-31')].reset_index(drop=True)
    assert len(old)==19557 and frame_digest(old)==PREFIX_SHA
    current=s.loc[s.date.dt.year.eq(2019),['ticker','date']].reset_index(drop=True)
    pd.testing.assert_frame_equal(current,base[['ticker','date']],check_exact=True)
    manifest.append(dict(source=str(RV),sha256=frame_digest(old),rows=len(old),end='2018-12-31',kind='S01'))
    refs={}
    with (DOC/'deep_530/sources.csv').open() as stream:
        for row in csv.DictReader(stream):
            if row['end']=='2019-12-31':
                assert row['ticker'] not in refs;refs[row['ticker']]=row
    assert set(refs)==set(NAMES)
    bars={}
    for t in NAMES:
        b=limited(BARS/(t+'.parquet'),['timestamp','open','high','low','close','volume'],'timestamp').sort_values('timestamp').reset_index(drop=True)
        assert b.timestamp.is_unique
        for c in ['open','high','low','close','volume']:b[c]=b[c].astype(np.float64)
        normalized=b.assign(ticker=t)[['ticker','timestamp','open','high','low','close','volume']]
        sha=frame_digest(normalized);assert len(b)==int(refs[t]['rows']) and sha==refs[t]['sha256'],f'Bar SHA {t}'
        manifest.append(dict(source=str(BARS/(t+'.parquet')),sha256=sha,rows=len(b),end='2019-12-31',kind='BARS_S02_P000'))
        bars[t]=b[['timestamp','open','close']]
    return base,F,s,bars,inv,pd.DataFrame(manifest)

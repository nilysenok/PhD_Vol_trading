"""Independent R11 §8 reader: only archive forecast files and frozen metadata.
No S01, bars, R10A data or other periods. No file reads on import.
"""
import hashlib
import io
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
from core import Interval
from fractions import Fraction
HERE=Path(__file__).resolve().parent;DOC=HERE.parents[2];PROJECT=DOC.parents[2]
RES=DOC/'g006/reserve';DATA=PROJECT/'data/regen/gl3v_gibrid'
NAMES=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')


def digest(x):return hashlib.sha256(np.ascontiguousarray(x,dtype='<f8').tobytes()).hexdigest()
def git(*args):return subprocess.check_output(['git',*args],cwd=PROJECT)


def read_inputs(*,authorized=False):
    assert authorized,'No archive read before separate R11 signal'
    assert PROJECT.name=='PhD_Vol_trading_gl3v_gibrid' and git('branch','--show-current').decode().strip()=='gl3-v-gibrid'
    path='docs/plany/gibrid/g006/reserve/R11.md'
    assert git('show',f'6c73e397b:{path}')==(PROJECT/path).read_bytes()
    frames=[];manifest=[]
    for suffix in ['inventory.csv','r1/roster.csv']:
        p=RES/suffix;blob=p.read_bytes();relative=p.relative_to(PROJECT)
        assert blob==git('show',f'c6b68beac:{relative}')
        manifest.append(dict(path=str(relative),sha=hashlib.sha256(blob).hexdigest(),kind='frozen_metadata'))
        frames.append(pd.read_csv(io.BytesIO(blob),dtype=str,keep_default_na=False))
    inventory,roster=frames
    assert len(inventory)==len(roster)==1053 and not inventory.duplicated(['n','pravilo']).any() and not inventory.pravilo.duplicated().any()
    assert inventory[['n','pravilo','family']].equals(roster[['n','pravilo','family']])
    F=[];base=None
    for j,row in enumerate(inventory.itertuples()):
        p=DATA/f'krug_{int(row.n)}/{row.pravilo}_T2019_h22.parquet'
        frame=pd.read_parquet(p,columns=['ticker','date','tp','rv',row.pravilo])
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
        sha=digest(f);assert sha==roster.digest.iloc[j]
        F.append(f);manifest.append(dict(path=str(p.relative_to(PROJECT)),sha=sha,kind='forecast',j=j,rule=row.pravilo,n=4284,date_max=str(frame.date.max().date())))
    F=np.column_stack(F).astype('<f8',copy=False);y=base.rv.to_numpy(float)
    assert F.shape==(4284,1053) and np.isfinite(y).all() and (y>0).all()
    matrix=pd.read_csv(RES/'r9/out/matrix.csv',dtype=str);index=matrix[matrix.decoder.eq('index')]
    assert len(index)==1 and int(index.rows.iloc[0])==4284 and int(index.cols.iloc[0])==1053 and digest(F)==index.forecast_sha.iloc[0]
    manifest.append(dict(path='matrix:forecast_sha/index',sha=digest(F),kind='matrix'))
    with (RES/'r10b/out/bounds.csv').open() as stream:
        header=stream.readline();lines=[line for line in stream if line.split(',',1)[0]=='C_H']
    ref=pd.read_csv(io.StringIO(header+''.join(lines)),dtype=str);assert len(ref)==1
    external=Interval(Fraction(ref.lower.iloc[0]),Fraction(ref.upper.iloc[0]))
    return base,F,inventory,pd.DataFrame(manifest),external

"""A522 second implementation. Only timestamp/open/close, 4 panel measures."""
import sys
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

OUT=Path(__file__).resolve().parent
PROJECT=OUT.parents[2]
CHECKS=PROJECT/'proverka'
PEER=PROJECT.parents[3]/'PhD_Vol_trading_gl3v_xgb'
PANEL=PEER/'data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
BEGIN=pd.Timestamp('2014-01-01')
ENDS=('2016-12-31','2018-12-31','2019-12-31','2025-12-31','2026-02-03')
NAMES='AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
COLS=['rv','am','mid','pm']
SLOTS=['rv','rv_morning','rv_midday','rv_evening']


def sha(frame):
    return hashlib.sha256(pd.util.hash_pandas_object(frame,index=False).to_numpy().tobytes()).hexdigest()


def read(path,fields,end):
    assert end in ENDS
    axis='date' if path==PANEL else 'timestamp'
    stop=pd.Timestamp(end)+pd.Timedelta(days=1)
    f=ds.field(axis)
    one=ds.dataset(path,format='parquet').to_table(columns=fields,filter=(f>=BEGIN)&(f<stop),use_threads=False).to_pandas()
    two=pd.read_parquet(path,columns=fields,filters=[(axis,'>=',BEGIN),(axis,'<',stop)])
    pd.testing.assert_frame_equal(one.reset_index(drop=True),two.reset_index(drop=True),check_exact=True)
    assert sha(one)==sha(two)
    assert one[axis].ge(BEGIN).all() and one[axis].lt(stop).all()
    return one


def mismatch(u,v):
    return ~(np.isfinite(u)&np.isfinite(v)&(abs(u-v)<=1e-14+1e-10*abs(v)))


def bars(table):
    t=pd.DatetimeIndex(table.timestamp)
    assert t.is_unique and t.is_monotonic_increasing and not t.hasnans
    c=table.close.to_numpy(float)
    o=table.open.to_numpy(float)
    assert (c>0).all() and (o>0).all() and np.isfinite(c).all() and np.isfinite(o).all()
    day=t.normalize()
    is_first=day[1:]!=day[:-1]
    lag=c[:-1]
    r2=np.square(np.log(c[1:]/lag))
    g=np.log(o[1:]/lag)
    a=np.log(c[1:]/o[1:])
    clock=t[1:]-day[1:]
    def at(m): return pd.Timedelta(minutes=m)
    am=(clock>=at(600))&(clock<at(720))
    mid=(clock>=at(720))&(clock<at(960))
    pm=(clock>=at(960))&(clock<=at(1130))
    x=pd.DataFrame(dict(rv=r2,first=r2*is_first,inner=r2*~is_first,am=r2*am,mid=r2*mid,pm=r2*pm,
                        extra_window=r2*~(am|mid|pm),cross=is_first&mismatch(g*g+a*a+2*g*a,r2),
                        no_cross=is_first&mismatch(g*g+a*a,r2)),index=day[1:])
    daily=x.groupby(level=0).sum()
    assert not mismatch(daily.inner+daily['first'],daily.rv).any()
    assert not mismatch(daily[['am','mid','pm','extra_window']].sum(axis=1),daily.rv).any()
    return daily


def stats(panel,b):
    assert panel.index.is_unique and panel.index.is_monotonic_increasing
    common=panel.index.intersection(b.index)
    m=panel.loc[common]
    z=b.loc[common]
    errors=mismatch(z[COLS],m[COLS])
    wrong={c:common[errors[c]] for c in COLS}
    wrong['absent']=panel.index.difference(b.index)
    wrong['extra']=b.index.difference(panel.index)
    result=dict(n=len(panel),absent=len(wrong['absent']),extra=len(wrong['extra']),
                err_day=mismatch(z.inner,m.rv).sum(),
                err_three=mismatch(z.am+z.mid+z.pm,m.rv).sum(),
                outside=z.extra_window.gt(1e-14).sum(),cross=z.cross.sum(),no_cross=z.no_cross.sum(),
                max_abs=(z.rv-m.rv).abs().max(),
                first_gap=int(panel.index[0] not in common or panel.index[0] in wrong['rv']))
    result.update({'err_'+c:len(wrong[c]) for c in COLS})
    return result,[(i,k) for k,v in wrong.items() for i in v]


def ref(name):
    return pd.concat([pd.read_csv(CHECKS/x/(name+'.csv')) for x,name in [('early_519',name),('',name+'_519')]],ignore_index=True)


def audit():
    sources=pd.read_csv(CHECKS/'BAR141_INPUT_AUDIT.csv').set_index(['period','ticker'])
    old=ref('INPUTS').set_index('end')
    candles=ref('SOURCES').set_index(['end','ticker'])
    sums=[];bad=[];files=[]
    for end in ENDS:
        panel=read(PANEL,['ticker','date',*SLOTS],end)
        panel=panel.loc[panel.ticker.isin(NAMES)].sort_values(['ticker','date']).reset_index(drop=True)
        assert not panel.duplicated(['ticker','date']).any() and set(panel.ticker)==set(NAMES)
        key=sha(panel[['ticker','date','rv']])
        assert key==old.loc[end,'sha256'] and len(panel)==old.loc[end,'rows']
        for ticker in NAMES:
            path=Path(sources.loc[('full',ticker),'source'])
            assert path==PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(ticker+'.parquet')
            frame=read(path,['timestamp','open','close'],end)
            before=candles.loc[(end,ticker)]
            assert len(frame)==before.rows and frame.timestamp.max()==pd.Timestamp(before['last'])
            p=panel.loc[panel.ticker.eq(ticker)].set_index('date')[SLOTS].copy()
            assert len(p)==before.personal
            p.columns=COLS
            b=bars(frame)
            counts,unmatched=stats(p,b)
            sums.append(dict(end=end,ticker=ticker,**counts))
            bad.extend((end,ticker,i,k) for i,k in unmatched)
            files.append(dict(end=end,ticker=ticker,rows=len(frame),first=frame.timestamp.min(),last=frame.timestamp.max(),
                              panel_sha256=key,all_fields=sha(p.reset_index()),bar_sha256=sha(frame)))
        print('SHA, calendar and units',end,'done',flush=True)
    assert len(sums)==85
    pd.DataFrame(sums).to_csv(OUT/'counts.csv',index=False)
    pd.DataFrame(bad,columns=['end','ticker','date','reason']).to_csv(OUT/'dates.csv',index=False)
    pd.DataFrame(files).to_csv(OUT/'inputs.csv',index=False)


if __name__=='__main__':
    assert sys.argv[1:]==['--verified']
    assert 'OK' in (OUT/'test.log').read_text()
    audit()

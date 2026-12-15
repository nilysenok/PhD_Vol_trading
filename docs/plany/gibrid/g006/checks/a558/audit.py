"""Independent A558. No imports from the author implementation; no forecasts."""
from pathlib import Path
import hashlib
import math
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[5]
DOC=ROOT/'docs/plany/gibrid'
PEER=ROOT.parent/'PhD_Vol_trading_gl3v_xgb'
PANEL=PEER/'data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
BARS=PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'
ENDS=('2016-12-31','2018-12-31','2019-12-31','2025-12-31','2026-02-03')
NAMES='AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
BEGIN=pd.Timestamp('2014-01-01')


def bound(end):
    if end not in ENDS or pd.Timestamp(end)>pd.Timestamp('2026-02-03'):
        raise ValueError('Unregistered prefix; rejected before I/O')
    return pd.Timestamp(end)+pd.Timedelta(days=1)


def sha(q):
    return hashlib.sha256(pd.util.hash_pandas_object(q,index=False).to_numpy().tobytes()).hexdigest()


def read(path,fields,end,axis):
    stop=bound(end)
    q=pd.read_parquet(path,columns=fields,filters=[(axis,'>=',BEGIN),(axis,'<',stop)])
    assert q[axis].ge(BEGIN).all() and q[axis].lt(stop).all()
    return q.reset_index(drop=True)


def reconstruct(q):
    stamp=pd.DatetimeIndex(q.timestamp)
    assert stamp.is_unique and stamp.is_monotonic_increasing and not stamp.hasnans
    c=q.close.to_numpy(float);o=q.open.to_numpy(float)
    assert np.isfinite(c).all() and np.isfinite(o).all() and (c>0).all() and (o>0).all()
    if len(c)<2:
        return pd.DataFrame(columns=['rv','bv','jump','continuous','indicator'],index=pd.DatetimeIndex([],name='date'),dtype=float)
    r=np.log(c[1:]/c[:-1]);day=stamp[1:].normalize()
    assert np.isfinite(r).all()
    output=[]
    for d,indices in pd.Series(np.arange(len(r)),index=day).groupby(level=0,sort=True):
        a=r[indices.to_numpy()]
        # Only consecutive returns from this date; first daily return may include the previous close.
        rv=math.fsum(float(x*x) for x in a)
        bv=(np.pi/2)*math.fsum(float(abs(x)*abs(y)) for x,y in zip(a[:-1],a[1:]))
        jump=max(rv-bv,0.);continuous=rv-jump
        output.append((d,rv,bv,jump,continuous,int(jump>0)))
    return pd.DataFrame(output,columns=['date','rv','bv','jump','continuous','indicator']).set_index('date')


def mismatch(a,b):
    a,b=np.asarray(a),np.asarray(b)
    return ~(np.isfinite(a)&np.isfinite(b)&(abs(a-b)<=1e-14+1e-10*abs(b)))


def compare(panel,recon,end,ticker):
    common=panel.index.intersection(recon.index)
    a,b=panel.loc[common],recon.loc[common]
    bad=[]
    counts=dict(n=len(panel),absent=len(panel.index.difference(recon.index)),extra=len(recon.index.difference(panel.index)))
    for reason,dates in [('absent',panel.index.difference(recon.index)),('extra',recon.index.difference(panel.index))]:
        bad.extend((end,ticker,str(x.date()),reason) for x in dates)
    for col in ['rv','jump']+(['bv'] if 'bv' in a else []):
        wrong=mismatch(b[col],a[col]);counts['err_'+col]=int(wrong.sum())
        counts['max_'+col]=float(abs(b[col]-a[col]).max()) if len(common) else np.nan
        bad.extend((end,ticker,str(x.date()),col) for x in common[wrong])
    wrong=b.indicator.to_numpy()!=a.jump.gt(0).to_numpy()
    counts['err_i']=int(wrong.sum());bad.extend((end,ticker,str(x.date()),'indicator') for x in common[wrong])
    counts['err_add']=int(mismatch(b.continuous+b.jump,b.rv).sum())
    counts['nonfinite']=int((~np.isfinite(a)).any(axis=1).sum())
    counts['negative']=int((a<0).any(axis=1).sum())
    counts['above']=int(a.jump.gt(a.rv).sum())
    zero=a.rv.eq(0)
    counts['zero_n']=int(zero.sum())
    for col in ['rv','jump']+(['bv'] if 'bv' in a else []):counts['zero_'+col+'_err']=int((a.loc[zero,col].ne(0)|b.loc[zero,col].ne(0)).sum())
    counts['zero_err']=int((b.loc[zero,['rv','continuous','jump']].ne(0).any(axis=1)|a.loc[zero,'jump'].ne(0)).sum())
    return dict(end=end,ticker=ticker,**counts),bad


def audit():
    test_log=(OUT/'TEST.txt').read_text()
    assert '8 passed' in test_log and 'failed' not in test_log and 'ERROR' not in test_log,'Synthetic tests must pass before source reads'
    expected=pd.read_csv(DOC/'g006/parts/a522/sources.csv').set_index(['end','ticker'])
    has_bv='bv' in pq.ParquetFile(PANEL).schema_arrow.names
    fields=['ticker','date','rv','jump']+(['bv'] if has_bv else [])
    previous_panel=None;previous_bars={};previous_recon={}
    rows=[];sources=[];issues=[];prefix=[]
    for end in ENDS:
        panel=read(PANEL,fields,end,'date').sort_values(['ticker','date']).reset_index(drop=True)
        assert set(panel.ticker)==set(NAMES) and not panel.duplicated(['ticker','date']).any()
        for c in fields[2:]:panel[c]=panel[c].astype(float)
        rvsha=sha(panel[['ticker','date','rv']]);panelsha=sha(panel[fields])
        assert set(expected.loc[end].rv_sha)=={rvsha},('A522 RV SHA',end)
        if previous_panel is not None:
            cutoff=pd.Timestamp(ENDS[ENDS.index(end)-1]);before=panel[panel.date.le(cutoff)].reset_index(drop=True)
            pd.testing.assert_frame_equal(before,previous_panel,check_exact=True)
        previous_panel=panel.copy()
        for ticker in NAMES:
            frame=read(BARS/(ticker+'.parquet'),['timestamp','open','close'],end,'timestamp')
            record=expected.loc[(end,ticker)]
            assert len(frame)==record.rows and sha(frame)==record.sha256,('A522 candle SHA',end,ticker)
            reconstruction=reconstruct(frame)
            p=panel[panel.ticker.eq(ticker)].set_index('date')[fields[2:]]
            count,bad=compare(p,reconstruction,end,ticker)
            count.update(first=str(p.index.min().date()),last=str(p.index.max().date()),has_bv=int(has_bv))
            for col in fields[2:]:count['tolerance_max_'+col]=float(1e-14+1e-10*p[col].abs().max())
            rows.append(count);issues.extend(bad)
            sources.append(dict(end=end,ticker=ticker,rv_sha=rvsha,s01_sha=panelsha,source_sha=sha(panel.loc[panel.ticker.eq(ticker),fields].reset_index(drop=True)),rows=len(frame),sha256=sha(frame),
                                first=frame.timestamp.min(),last=frame.timestamp.max(),personal=len(p),reconstructed=len(reconstruction)))
            if ticker in previous_bars:
                before=frame[frame.timestamp.le(previous_bars[ticker].timestamp.max())].reset_index(drop=True)
                pd.testing.assert_frame_equal(before,previous_bars[ticker],check_exact=True)
                old=previous_recon[ticker]
                pd.testing.assert_frame_equal(reconstruction.loc[old.index],old,check_exact=True)
                prefix.append(dict(end=end,ticker=ticker,rows=len(old),exact=True))
            previous_bars[ticker]=frame.copy();previous_recon[ticker]=reconstruction.copy()
        print('A558 independently reconstructed',end,flush=True)
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/'summary.csv',index=False)
    pd.DataFrame(sources).to_csv(OUT/'sources.csv',index=False)
    pd.DataFrame(issues,columns=['end','ticker','date','reason']).to_csv(OUT/'issues.csv',index=False)
    pd.DataFrame(prefix).to_csv(OUT/'prefix.csv',index=False)
    failures=['absent','extra','err_rv','err_jump','err_i','err_add','nonfinite','negative','above','zero_err']+(['err_bv'] if has_bv else [])
    print('FAILURE_COUNTS',summary[failures].sum().to_dict(),flush=True)
    assert summary[failures].eq(0).all().all(),'Registered identity failed; retain all issues'
    print('PASS85 combinations,68 exact prefix comparisons; BV present',has_bv,'no forecasting/QLIKE/statistical tests',flush=True)

if __name__=='__main__':
    assert sys.argv[1:]==['--approved']
    audit()

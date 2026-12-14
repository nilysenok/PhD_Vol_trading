"""Независимый T0: только даты, исходные факты и опоры, без потерь."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[6]
OUT = Path(__file__).resolve().parent
DATA = ROOT / 'data/regen/gl3v_gibrid'
UP = ROOT.parent
CUT = pd.Timestamp('2026-02-03')
TICKERS = ('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')
KEY = ['ticker','date','tp','rv']
HAR = UP/'PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2'
LG = UP/'PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/ryady'
PRICE = UP/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
MANIFEST = []


def read(path, columns, targets=True):
    # Push both bounds into parquet reader, before materializing observations.
    filters = [('date','>=',pd.Timestamp('2014-01-01')),('date','<=',CUT)]
    if targets:
        filters += [('tp','<=',CUT)]
    p = pd.read_parquet(path, columns=columns, filters=filters)
    p = p[p.ticker.isin(TICKERS)].sort_values(['ticker','date']).reset_index(drop=True)
    assert not p.duplicated(['ticker','date']).any(), str(path)
    assert p.date.max() <= CUT
    if targets:
        assert p.tp.max() <= CUT
    digest = hashlib.sha256(p.to_csv(index=False,float_format='%.17g',date_format='%Y-%m-%dT%H:%M:%S.%f').encode()).hexdigest()
    MANIFEST.append(dict(path=str(path),columns='|'.join(columns),n=len(p),safe_slice_sha256=digest,physical_rows=pq.ParquetFile(path).metadata.num_rows))
    return p


def axis_check(p, raw, h, union=False):
    """Retain each query, including every absent key and insufficient suffix."""
    union_dates = np.sort(raw.date.unique())
    chunks = []
    for ticker, q in p.groupby('ticker',sort=False):
        r = raw[raw.ticker.eq(ticker)].sort_values('date')
        dates = union_dates if union else r.date.to_numpy()
        origin = np.searchsorted(dates,q.date.to_numpy())
        valid_origin = origin < len(dates)
        valid_origin[valid_origin] &= dates[origin[valid_origin]] == q.date.to_numpy()[valid_origin]
        valid = valid_origin & (origin+h < len(dates))
        tp = np.full(len(q), np.datetime64('NaT'),dtype='datetime64[ns]')
        tp[valid] = dates[origin[valid]+h]
        facts = pd.Series(r.rv.to_numpy(),index=r.date).reindex(tp).to_numpy()
        window_mean = np.full(len(q),np.nan)
        window_sum = window_mean.copy()
        # Exact ordinary np mean/sum, no prefix cancellation changing equality.
        aligned = pd.Series(r.rv.to_numpy(),index=r.date).reindex(dates).to_numpy()
        if len(dates) > h:
            windows = np.lib.stride_tricks.sliding_window_view(aligned, h)
            pos = np.flatnonzero(valid)
            selected = windows[origin[pos]+1]
            complete = np.isfinite(selected).all(axis=1)
            window_mean[pos[complete]] = np.mean(selected[complete],axis=1)
            window_sum[pos[complete]] = np.sum(selected[complete],axis=1)
        chunks.append(pd.DataFrame(dict(index=q.index,ticker=ticker,origin_present=valid_origin,suffix_present=valid,
            target_present=np.isfinite(facts),tp_match=tp==q.tp.to_numpy(),rv_match=facts==q.rv.to_numpy(),
            abs_rv_diff=np.abs(facts-q.rv.to_numpy()),window_complete=np.isfinite(window_mean),
            mean_match=window_mean==q.rv.to_numpy(),sum_match=window_sum==q.rv.to_numpy())))
    return pd.concat(chunks).set_index('index').sort_index()


def summarize_axis(p, audit, source,period,h,axis):
    rows=[]
    for ticker in ('ALL',)+TICKERS:
        m=np.ones(len(p),dtype=bool) if ticker=='ALL' else p.ticker.eq(ticker).to_numpy()
        q=p[m]; a=audit.loc[q.index]
        days=(q.tp-q.date).dt.days
        row=dict(source=source,period=period,h=h,axis=axis,ticker=ticker,n=len(q),
            missing_origin=int((~a.origin_present).sum()),missing_suffix=int((~a.suffix_present).sum()),
            missing_target=int((~a.target_present).sum()),tp_mismatch=int((~a.tp_match).sum()),
            rv_mismatch=int((~a.rv_match).sum()),max_abs_rv_diff=float(a.abs_rv_diff.max()),
            window_complete=int(a.window_complete.sum()),mean_matches=int(a.mean_match.sum()),sum_matches=int(a.sum_match.sum()),
            weekend_targets=int(q.tp.dt.dayofweek.ge(5).sum()),days_min=days.min(),days_max=days.max(),
            year_crossings=int(q.date.dt.year.ne(q.tp.dt.year).sum()),max_date=q.date.max(),max_tp=q.tp.max())
        rows.append(row)
    return rows


def splits(p,source,period,h):
    rows=[]
    for ticker in TICKERS:
        q=p[p.ticker.eq(ticker)]
        for name,start,end in [('2014_2015','2014-01-01','2015-12-31'),('2016','2016-01-01','2016-12-31'),('2014_2017','2014-01-01','2017-12-31'),('2018','2018-01-01','2018-12-31')]:
            rows.append(dict(source=source,period=period,h=h,ticker=ticker,split=name,n=int((q.date.between(start,end)&q.tp.between(start,end)).sum())))
        for year in (2016,2017,2018):
            end=pd.Timestamp(f'{year}-12-31')
            rows.append(dict(source=source,period=period,h=h,ticker=ticker,split=f'cutoff_{year}',n=int((q.date.le(end)&q.tp.le(end)).sum())))
    return rows


def original(kind,period,h):
    frames=[]
    for tag in (('full','Y2026') if period=='extended' else (period,)):
        if kind=='HARJ':
            name='HARJ_K14.L6250.J5-6-8-10-12.W62.U125'+(f'_{tag}' if tag!='full' else '')+f'_h{h}.parquet'
            path=HAR/('ryady_2026' if tag=='Y2026' else 'ryady')/name
        else:
            path=LG/('ryady_2026' if tag=='Y2026' else '')/f'LGBM_NH_{tag}_h{h}.parquet'
        frames.append(read(path,KEY+['f']))
    p=pd.concat(frames,ignore_index=True).sort_values(['ticker','date']).reset_index(drop=True)
    assert not p.duplicated(['ticker','date']).any()
    return p


def compare(query, reference, col, refcol, label,period,h):
    x=query.merge(reference[['ticker','date','tp','rv',refcol]],on=['ticker','date'],how='left',suffixes=('','_r'),indicator=True,validate='one_to_one')
    missing=x._merge.ne('both')
    values=x[refcol+'_r'] if refcol in query else x[refcol]
    a=x[col].to_numpy();b=values.to_numpy()
    return dict(period=period,h=h,comparison=label,n=len(x),missing_keys=int(missing.sum()),
        tp_mismatch=int((x.tp!=x.tp_r).sum()),rv_mismatch=int((x.rv!=x.rv_r).sum()),
        value_mismatch=int((a!=b).sum()),max_abs_diff=float(np.nanmax(np.abs(a-b))))


def main():
    assert ROOT.name=='PhD_Vol_trading_gl3v_gibrid',ROOT
    raw=read(PRICE,['ticker','date','rv'],False)
    axis_rows=[];split_rows=[];comparisons=[];identities=[]
    for period in ('full','T2019','extended'):
        for h in (1,5,22):
            p=read(DATA/f'krug_152/H152_P22_{period}_h{h}.parquet',KEY+['f_harj','L','w','M','D','C','H152_P22'])
            reconstructed=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)+p.D)
            rel=np.abs(reconstructed/p.H152_P22-1)
            identities.append(dict(period=period,h=h,n=len(p),above_tolerance=int((rel>1e-12).sum()),max_relative_diff=float(rel.max())))
            for source,frame in [('H152',p),('HARJ',original('HARJ',period,h)),('LG',original('LG',period,h))]:
                for union in (False,True):
                    a=axis_check(frame,raw,h,union)
                    axis_rows+=summarize_axis(frame,a,source,period,h,'union' if union else 'individual')
                split_rows+=splits(frame,source,period,h)
                if source!='H152':
                    comparisons.append(compare(p,frame,'f_harj' if source=='HARJ' else 'L','f',f'H152_{source}_original',period,h))
            for n,rule,col,pcol in ((36,'','B','f_harj'),(37,'U','B','L'),(38,'SIGN','B','L'),(38,'TAIL','B','L'),(38,'CROSS','B','L')):
                filename=f'H36_{period}_h{h}.parquet' if n==36 else f'H{n}_{rule}_{period}_h{h}.parquet'
                a=read(DATA/f'krug_{n}'/filename,KEY+[col])
                comparisons.append(compare(p,a,pcol,col,f'H152_archive{n}_{rule}',period,h))
            print('DONE',period,h,flush=True)
    tables={'AXIS':pd.DataFrame(axis_rows),'SPLITS':pd.DataFrame(split_rows),'COMPONENTS':pd.DataFrame(comparisons),'IDENTITY':pd.DataFrame(identities),'MANIFEST':pd.DataFrame(MANIFEST)}
    for name,p in tables.items():p.to_csv(OUT/f'{name}.csv',index=False)
    primary=tables['AXIS'].query("axis=='individual' and ticker=='ALL'")
    ok=not primary[['missing_origin','missing_suffix','missing_target','tp_mismatch','rv_mismatch']].to_numpy().any()
    ok &= not tables['COMPONENTS'][['missing_keys','tp_mismatch','rv_mismatch','value_mismatch']].to_numpy().any()
    ok &= not tables['IDENTITY'].above_tolerance.any()
    result=dict(pass_T0=bool(ok),raw_rows=len(raw),zero_rv=int(raw.rv.eq(0).sum()),raw_min=str(raw.date.min()),raw_max=str(raw.date.max()),tables={k:len(v) for k,v in tables.items()},no_losses_or_forecasts_computed=True)
    (OUT/'RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return 0 if ok else 1


if __name__=='__main__':raise SystemExit(main())

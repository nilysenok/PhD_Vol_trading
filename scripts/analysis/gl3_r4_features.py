# -*- coding: utf-8 -*-
"""Round4 causal feature blocks; all numeric readers restricted to dev."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT/'data/regen'
OUT = REG/'gl3_r4'
TABLES = ROOT/'docs/tables/gl3_r4'
LAST = pd.Timestamp('2021-12-31')
READS = []
SECTOR = {'LKOH':'OG','NVTK':'OG','TATN':'OG','SBER':'FN','VTBR':'FN','MOEX':'FN',
          'HYDR':'EU','IRAO':'EU','OGKB':'EU','ALRS':'MM','MTLR':'MM','MTSS':'TL','RTKM':'TL','MGNT':'CN','PHOR':'CH'}


def read_dev(path, columns=None, timecol='date'):
    path = Path(path)
    assert 'test_locked' not in path.parts
    end = LAST+pd.Timedelta(days=1) if timecol != 'date' else LAST
    op = '<' if timecol != 'date' else '<='
    d = pd.read_parquet(path, columns=columns, filters=[(timecol, op, end)])
    d[timecol] = pd.to_datetime(d[timecol])
    assert len(d) and pd.to_datetime(d[timecol]).max() < LAST+pd.Timedelta(days=1)
    READS.append(dict(path=str(path.relative_to(ROOT)), columns=list(d), n=len(d),
                      last=str(d[timecol].max()), decoded_dev_sha256=hashlib.sha256(pd.util.hash_pandas_object(d,index=False).values.tobytes()).hexdigest()))
    return d


def inputs():
    cfg = json.loads((REG/'features_pit_v3.config.json').read_text())
    a = read_dev(REG/'features_pit_v3.parquet', ['date','ticker']+cfg['feature_cols'])
    a = a.sort_values(['ticker','date']).reset_index(drop=True)
    gap = read_dev(REG/'R2/feat/_work/gap_daily.parquet', ['date','ticker','gap_on'])
    xs = read_dev(REG/'R2/feat/_work/xs_full.parquet', ['date','ticker','value','amihud'])
    ext = read_dev(REG/'R2/feat/_work/ext1840_daily.parquet', ['date','rv','ser'])
    evenings = []
    for tk in sorted(a.ticker.unique()):
        b = read_dev(ROOT/f'data/iss_check/bars_10m_full/{tk}.parquet', ['begin','close'], 'begin')
        b = b.sort_values('begin'); b['date'] = b.begin.dt.normalize()
        r = np.log(b.close.where(b.close>0)).groupby(b.date).diff()
        e = r.pow(2).where(b.begin.dt.hour >= 19).groupby(b.date).sum(min_count=1)
        evenings.append(e.rename('evening_actual').reset_index().assign(ticker=tk))
    evening = pd.concat(evenings, ignore_index=True)
    a = a.merge(gap,on=['date','ticker'],how='left',validate='1:1').merge(xs,on=['date','ticker'],how='left',validate='1:1')
    a = a.merge(evening,on=['date','ticker'],how='left',validate='1:1')
    for ser in ('BR','USD'):
        z = ext[ext.ser == ser][['date','rv']].rename(columns={'rv':'external_'+ser})
        a = a.merge(z,on='date',how='left',validate='m:1')
    # Official publication END dates, not rule-generated Jan1 known_from.
    # Only decode calendar identifiers for events published by dev boundary.
    meta = pd.read_csv(ROOT/'data/calendar/imoex_rebal_official.csv',usecols=['date','known_from'])
    ev = meta[(meta.known_from <= '2021-12-31') & (meta.date <= '2021-12-31')].apply(pd.to_datetime)
    READS.append(dict(path='data/calendar/imoex_rebal_official.csv',columns=['date','known_from'],n=len(ev),
                      last=str(ev.date.max()),decoded_dev_sha256=hashlib.sha256(pd.util.hash_pandas_object(ev,index=False).values.tobytes()).hexdigest()))
    return a, cfg['feature_cols'], ev


def build(a, events, h):
    a = a.sort_values(['ticker','date']).reset_index(drop=True).copy()
    g = a.groupby('ticker',sort=False)
    rv = a.rv.where(a.rv>0)
    ret = np.log(a.close.where(a.close>0)).groupby(a.ticker).diff()
    x = a[['date','ticker']].copy()
    blocks = {}
    x['b1_evening_previous'] = g.evening_actual.shift(1)
    x['b1_gap_sigma'] = a.gap_on/np.sqrt(g.rv.shift(1).where(lambda z:z>0))
    x['b1_night_share'] = a.gap_on.pow(2)/(a.gap_on.pow(2)+rv)
    # Raw gap is already part of final h1; h5/h22 add it once.
    x['b1_gap'] = a.gap_on
    blocks['B1'] = [c for c in x if c.startswith('b1_')]
    daily = a.groupby('date').first().sort_index()
    rvi = daily.close_RVI.where(daily.close_RVI>0)
    x['b2_rvi_change'] = a.date.map(np.log(rvi).diff())
    x['b2_rvi_deviation22'] = a.date.map(rvi/rvi.rolling(22,min_periods=22).mean()-1)
    x['b2_vol_of_vol22'] = g.rv.transform(lambda s:s.rolling(22,min_periods=22).std())
    r = a[['date','ticker']].assign(ret=ret).pivot(index='date',columns='ticker',values='ret').sort_index()
    disp = r.var(axis=1,ddof=1)
    corr = r.rolling(22,min_periods=22).corr()
    corrs = {}
    for date, mat in corr.groupby(level=0):
        m = mat.droplevel(0).reindex(index=r.columns,columns=r.columns).values
        vals = m[np.triu_indices(len(m),1)]
        corrs[date] = float(np.mean(vals)) if np.isfinite(vals).all() else np.nan
    x['b2_cross_return_dispersion'] = a.date.map(disp)
    x['b2_pair_corr22'] = a.date.map(pd.Series(corrs))
    x['b2_sector_rv'] = np.nan
    for tk,sector in SECTOR.items():
        col='rv_MOEX'+sector
        if col in a: x.loc[a.ticker.eq(tk),'b2_sector_rv'] = a.loc[a.ticker.eq(tk),col].values
    blocks['B2'] = [c for c in x if c.startswith('b2_')]
    x['b3_rv_BR'] = a.external_BR
    x['b3_rv_USDRUB'] = a.external_USD
    if h==22: x['b3_rate_change'] = a.key_rate_cbr_diff1
    blocks['B3'] = [c for c in x if c.startswith('b3_')]
    jump = a.jump.clip(lower=0)
    for w in (5,22):
        x[f'b4_jump_intensity{w}'] = jump.gt(0).astype(float).groupby(a.ticker).transform(lambda s:s.rolling(w,min_periods=w).mean())
    x['b4_signed_jump'] = jump*np.sign(ret)
    x['b4_negative_semivariance_share'] = a.rsv_neg/rv
    x['b4_leverage'] = ret*rv
    blocks['B4'] = [c for c in x if c.startswith('b4_')]
    med60 = g.value.transform(lambda s:s.rolling(60,min_periods=60).median().shift(1))
    x['b5_turnover_relative60'] = a.value/med60.where(med60>0)
    x['b5_amihud'] = a.amihud
    x['b5_turnover_spike'] = (x.b5_turnover_relative60>2).astype(float).where(x.b5_turnover_relative60.notna())
    blocks['B5'] = [c for c in x if c.startswith('b5_')]
    # Counts use the chapter3 convention h business weekdays, no realized future RVI.
    counts = {}
    for date in sorted(a.date.unique()):
        date = pd.Timestamp(date)
        if date < pd.Timestamp('2018-01-01'):
            counts[date] = np.nan  # official calendar does not cover prior years
        else:
            counts[date] = int(((events.known_from < date)&(events.date>date)&(events.date<=date+pd.offsets.BDay(h))).sum())
    x['b6_index_rebalance_count'] = a.date.map(pd.Series(counts))
    blocks['B6'] = ['b6_index_rebalance_count']
    if h>1:
        x['window_RVI_mean'] = a.date.map(rvi.rolling(h,min_periods=h).mean())
        x['window_HAR_q66'] = g.rv.transform(lambda s:s.rolling(66,min_periods=66).mean())
        # b6 count already counts events in h window; no duplicate column.
    x['rvi_high'] = a.date.map((rvi>rvi.expanding(min_periods=22).median().shift(1)).astype(float))
    rank = rvi.rolling(253,min_periods=253).apply(lambda z:np.mean(z[:-1]<=z[-1]),raw=True)
    x['stress_RVI'] = a.date.map(rank>2/3)
    x['stress_RV'] = g.rv.transform(lambda s:s.rolling(23,min_periods=23).apply(lambda z:np.mean(z[:-1]<=z[-1]),raw=True))>2/3
    x['rvi_level'] = a.close_RVI
    return x.replace([np.inf,-np.inf],np.nan), blocks


def assert_asof(reference_date, expected_date):
    """Feature-date provenance contract (same-day18:50, previous evening)."""
    if not np.array_equal(np.asarray(reference_date),np.asarray(expected_date)):
        raise AssertionError('Feature origin shifted: day d+1 is not aligned with forecast d')


def mutation_checks(a, events):
    rows=[]
    cuts=[pd.Timestamp('2018-06-15'),pd.Timestamp('2020-03-16'),pd.Timestamp('2021-06-15')]
    for h in (1,5,22):
        original, blocks=build(a,events,h)
        features=sum(blocks.values(),[])+[c for c in original if c.startswith('window_')]+['rvi_high','stress_RVI','stress_RV','rvi_level']
        shifted=original.groupby('ticker')[features+['date']].shift(-1)
        for cut in cuts:
            altered=a.copy(); mask=altered.date>cut
            cols=['rv','close','close_RVI','gap_on','evening_actual','value','amihud','external_BR','external_USD','jump','rsv_neg','key_rate_cbr_diff1']+[c for c in a if c.startswith('rv_MOEX')]
            for j,c in enumerate(cols):altered.loc[mask,c]=altered.loc[mask,c]*(1.7+j/10)
            ev=events.copy(); future=ev.known_from>cut
            ev.loc[future,'date'] += pd.Timedelta(days=17)
            changed,_=build(altered,ev,h)
            pre=original.date<=cut
            for col in features:
                p=original.loc[pre,col].values;q=changed.loc[pre,col].values
                clean=np.array_equal(p,q,equal_nan=True)
                caught=False
                shifted_rows=pre & shifted.date.notna()
                try:assert_asof(shifted.loc[shifted_rows,'date'],original.loc[shifted_rows,'date'])
                except AssertionError:caught=True
                rows.append(dict(h=h,feature=col,cut=str(cut.date()),future_mutation_invariant=clean,forward_day_shift_caught=caught))
    d=pd.DataFrame(rows)
    assert d.future_mutation_invariant.all() and d.forward_day_shift_caught.all()
    return d

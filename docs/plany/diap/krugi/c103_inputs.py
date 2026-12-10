"""Pure C103 raw session features; no file reading or implicit hour filter."""
import numpy as np
import pandas as pd


def normalize(raw):
    b = raw.copy().reset_index(drop=True)
    b['vremya'] = pd.to_datetime(b.vremya)
    if b.vremya.duplicated().any() or not b.vremya.is_monotonic_increasing:
        raise ValueError('raw bars must be unique and sorted')
    b['den'] = b.vremya.dt.normalize()
    b['decision_time'] = b.vremya+pd.Timedelta(minutes=10)
    b['vplus'] = b.volume.clip(lower=0)
    b['typical'] = (b.high+b.low+b.close)/3
    b['minute'] = b.vremya.dt.hour*60+b.vremya.dt.minute
    return b


def standard_days(b):
    part = b[(b.minute>=600)&(b.minute<1140)&(b.vremya.dt.weekday<5)]
    d = part.groupby('den').agg(high=('high','max'),low=('low','min'),
        close=('close','last'),volume=('vplus','sum'))
    prev = d.close.shift()
    tr = pd.concat([d.high-d.low,(d.high-prev).abs(),(d.low-prev).abs()],axis=1).max(axis=1)
    d['atr20'] = tr.where(prev.notna()).rolling(20,min_periods=20).mean()
    d['vol20'] = d.volume.rolling(20,min_periods=20).median()
    d['P'] = (d.high+d.low+d.close)/3
    d['S1'],d['S2'] = 2*d.P-d.high,d.P-d.high+d.low
    return d


def day_features(b,d):
    """Previous completed standard and raw dates; never current daily close."""
    raw = b.groupby('den').agg(close_full=('close','last'))
    opening = b[(b.minute<630)&(b.vplus>0)].copy()
    opening['pv'] = opening.typical*opening.vplus
    op = opening.groupby('den').agg(v=('vplus','sum'),pv=('pv','sum'),n=('vplus','size'))
    raw['opening'] = (op.pv/op.v).where(op.n>=2)
    raw['opening_count'] = op.n.reindex(raw.index).fillna(0).astype(int)
    raw['previous_close'] = raw.close_full.shift()
    raw['N'] = np.log(raw.opening/raw.previous_close)
    raw['D'] = np.log(raw.close_full/raw.opening)
    raw['previous_N'],raw['previous_D'] = raw.N.shift(),raw.D.shift()
    raw['phase_defined'] = (raw.opening.notna()&raw.previous_close.notna()).shift(fill_value=False)
    indices = d.index.searchsorted(raw.index,side='left')-1
    for column in ('P','S1','S2','atr20','vol20','close'):
        raw[column] = [d[column].iloc[j] if j>=0 else np.nan for j in indices]
    return raw


def complete_blocks(b,minutes):
    """Calendar cells; absent or duplicated slots never compressed."""
    records = []
    for start,part in b.groupby(b.vremya.dt.floor(f'{minutes}min'),sort=True):
        expected = pd.date_range(start,periods=minutes//10,freq='10min')
        if not pd.DatetimeIndex(part.vremya).equals(expected):
            continue
        q = float(part.vplus.sum())
        weighted = float((part.typical*part.vplus).sum()/q) if q>0 else np.nan
        records.append(dict(start=start,end=start+pd.Timedelta(minutes=minutes),
            first_bar=int(part.index[0]),bar=int(part.index[-1]),q=q,
            r=float(np.log(part.close.iloc[-1]/part.open.iloc[0])),
            close=float(part.close.iloc[-1]),open=float(part.open.iloc[0]),
            W=weighted,z=float((part.close.iloc[-1]-weighted)/weighted),
            last_positive=bool(part.vplus.iloc[-1]>0)))
    return pd.DataFrame(records)


def hourly(b):
    h = complete_blocks(b,60)
    if h.empty:
        return h
    positive = h.q>0
    logs = np.log(h.loc[positive,'q'])
    h['v'] = np.nan
    h.loc[positive,'v'] = logs-logs.rolling(200,min_periods=200).mean().shift()
    h['volume_ready'] = (positive.astype(int).cumsum()-positive.astype(int))>=200
    h['entry_bar'],h['exit_bar'],h['label_end'],h['y'] = -1,-1,pd.NaT,np.nan
    for j,row in h.iterrows():
        entry = int(row.bar)+1
        target = row.start+pd.Timedelta(hours=2)
        exit_ = int(b.vremya.searchsorted(target))
        if entry<len(b) and b.vremya.iloc[entry]==row.end and exit_<len(b):
            h.loc[j,['entry_bar','exit_bar','label_end','y']] = [entry,exit_,
                b.vremya.iloc[exit_],float(np.log(b.open.iloc[exit_]/b.open.iloc[entry]))]
    return h


def prepare(raw):
    b = normalize(raw)
    d = standard_days(b)
    return dict(bars=b,standard=d,days=day_features(b,d),hours=hourly(b))


def load_markets():
    """Explicit full-raw book and unchanged standard-control signal frame.

    No whole data-file SHA and no D.zagruzit; only bounded raw reads.
    D.sobrat_rynok's hour filter is confined to the legacy signal frame.
    This function must not run historically before the financial-frame gate.
    """
    import csv
    from pathlib import Path
    import sys
    import pyarrow.parquet as pq
    root = Path(__file__).resolve().parents[4]
    sys.path.insert(0,str(root/'scripts/diap'))
    import c_dannye as D
    import c_dividendy as DV
    import c_indeks as IX
    from c103_units import adjust_bars,adjust_dividends,load_actions
    end = pd.Timestamp('2021-12-30')
    parts = []
    for ticker in D.BUMAGI:
        part = pq.read_table(D.PUTI['M10']/f'{ticker}.parquet',
            columns=['timestamp','open','high','low','close','volume'],
            filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),
                ('timestamp','<',end+pd.Timedelta(days=1))]).to_pandas()
        part = part.rename(columns={'timestamp':'vremya'})
        part['ticker'] = ticker
        parts.append(part[['ticker','vremya','open','high','low','close','volume']])
    original_raw = pd.concat(parts,ignore_index=True).sort_values(['ticker','vremya']).reset_index(drop=True)
    actions = load_actions()
    raw = pd.concat([adjust_bars(part,ticker,actions) for ticker,part in
        original_raw.groupby('ticker',sort=True)],ignore_index=True)
    records = []
    with Path(D.PUTI['dividendy']).open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['godna_korr']=='1' and pd.Timestamp(row['last_cum_date'])<=end:
                records.append(dict(ticker=str(row['ticker']),last_cum=pd.Timestamp(row['last_cum_date']),
                    dps=float(row['dps_v_cenah'])))
    dividends = pd.DataFrame(records,columns=['ticker','last_cum','dps'])
    original_dividends = dividends.sort_values(['ticker','last_cum']).reset_index(drop=True)
    dividends = adjust_dividends(original_dividends,actions)
    index_days,index_bars,rate = D.chitat_imoex(D.PUTI['imoex'],end),IX.chitat(D.PUTI['imoex'],end),D.stavka('razrabotka')
    rate = rate[rate.index>=raw.vremya.min().normalize()]
    original_standard = D.sobrat_rynok(original_raw,index_days,rate,'M10','razrabotka',end,
        dividendy=original_dividends,indeks=index_bars)
    standard = D.sobrat_rynok(raw,index_days,rate,'M10','razrabotka',end,
        dividendy=dividends,indeks=index_bars)
    bars = {}
    for ticker,part in raw.groupby('ticker',sort=True):
        b = normalize(part.drop(columns='ticker'))
        bars[ticker] = DV.dobavit_stolbcy(b,dividends[dividends.ticker==ticker])
    full = dict(standard,bary=bars,
        setka=pd.DatetimeIndex(sorted(set(raw.vremya))),
        dni=pd.DatetimeIndex(sorted(set(raw.vremya.dt.normalize()))))
    for b in bars.values():
        b['i_setki'] = full['setka'].searchsorted(b.vremya).astype('int64')
        b['i_dnya'] = full['dni'].searchsorted(b.den).astype('int64')
    sources = dict(original_raw=original_raw,normalized_raw=raw,
        original_dividends=original_dividends,normalized_dividends=dividends,
        unit_actions=actions,index_days=index_days,index_bars=index_bars,rate=rate)
    return full,standard,original_standard,sources


def carry_legacy(standard_bars,positions,raw_bars):
    """Past-only carry; preserves every legacy fill timestamp exactly."""
    changes = np.flatnonzero(np.asarray(positions)!=np.r_[0.,np.asarray(positions)[:-1]])
    if not standard_bars.vremya.iloc[changes].isin(raw_bars.vremya).all():
        raise ValueError('legacy transition timestamp missing from raw frame')
    previous = standard_bars.vremya.searchsorted(raw_bars.vremya,side='right')-1
    return np.where(previous>=0,np.asarray(positions)[np.maximum(previous,0)],0.)


def cut_warmup(positions,timestamps,start='2015-01-01'):
    """Discard entire series originating in warmup; no phantom start fill."""
    output = np.zeros(len(positions))
    blocked,previous = False,0.
    for i,(value,time) in enumerate(zip(positions,pd.to_datetime(timestamps))):
        if value==0:
            blocked = False
        elif previous==0:
            blocked = time<pd.Timestamp(start)
        if time>=pd.Timestamp(start) and not blocked:
            output[i] = value
        previous = value
    return output

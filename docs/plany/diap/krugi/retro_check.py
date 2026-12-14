"""Audit only archived independent R ledgers. No signal or market routines."""
import argparse
import datetime
import os
import hashlib
import json
from pathlib import Path
import math

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ARCHIVE = ROOT / 'data/run'
OUT = HERE.parent / 'state/retro_check.json'
START = pd.Timestamp('2015-01-01')
STOP = pd.Timestamp('2021-12-31')
HASHES = {}


def fingerprint(p):
    with p.open('rb') as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    HASHES[str(p.relative_to(ROOT))] = digest.hexdigest()


def read(path, columns=None):
    if path.resolve() != path or ARCHIVE not in path.parents:
        raise ValueError('foreign archive')
    fingerprint(path)
    return pd.read_parquet(path, columns=columns)


def events(path):
    fingerprint(path)
    return [json.loads(row) for row in path.read_text().splitlines()]


def period(df, col):
    dates = pd.to_datetime(df[col])
    if len(dates) and (dates.isna().any() or dates.min().year < 2014 or dates.max() >= STOP):
        raise ValueError('R only')
    return df.loc[dates >= START]


def summaries(d, top):
    d = period(d, 'den')
    if d.duplicated(['ticker', 'den']).any() or d.ticker.nunique() != 17:
        raise ValueError('duplicate/incomplete ticker-day keys')
    panel = d.pivot(index='den', columns='ticker', values='net').fillna(0.)
    loss = panel.lt(0.).sum(axis=1).ge(3)
    daily = panel.sum(axis=1)
    return dict(net=math.fsum(daily), fees=math.fsum(d.komissiya),
                turnover=math.fsum(d.oborot), entries=int(d.vhody.sum()),
                sync_loss=math.fsum(daily[loss]), sync_days=int(loss.sum()),
                top5=math.fsum(top), worst=float(daily.min()))


REF = ARCHIVE/'diap_c104_independent_01/S5-1/primary'
SLICES = {}
MARKET = {}
REGIME = {}
FIELDS = ('body','gap','div','gapnight')


def regimes():
    last = {}
    for p in sorted(REF.glob('*_positions.parquet')):
        t = p.name.split('_')[0]
        f = read(p, ['vremya','open','close','div'])
        period(f,'vremya')
        f = f.set_index('vremya',verify_integrity=True).sort_index()
        standard = REF.parents[1]/'control_S5/normalized_cut_standard'/p.name
        MARKET[t] = read(standard, ['vremya','open','close','div']).set_index('vremya',verify_integrity=True)
        last[t] = f.close.groupby(f.index.normalize()).last()
    prices = pd.DataFrame(last).sort_index()
    assert len(last)==17
    ratios = (prices.shift(1)/prices.shift(21))-1.
    for day, group in ratios.iterrows():
        if group.count()<9:
            REGIME[day]='unknown'
        else:
            med = group.median()
            REGIME[day]='up' if med>0 else 'down' if med<0 else 'flat'


def rollup(values, group, keys=()):
    out = {k:0. for k in keys}
    for k,g in values.groupby(group):
        out[str(k)] = math.fsum(g)
    return out


def slice_book(key,d,t):
    d = period(d,'den')
    if 'profit' in t:
        t = t.rename(columns={'entry':'vhod','end':'vyhod','profit':'rezultat'}).copy()
        t.loc[t.right_mark,'vyhod'] = pd.NaT
    t = period(t,'vhod')
    end = pd.to_datetime(t.vyhod).dt.normalize()
    start = pd.to_datetime(t.vhod)
    days = (end-start.dt.normalize()).dt.days
    clock = pd.Series(np.searchsorted([11,14,18],start.dt.hour,side='right'), index=t.index)
    length = days.map(lambda z:'open' if pd.isna(z) else str(min(2,int(z))))
    regime = d.den.map(REGIME).fillna('unknown')
    row = dict(tickers=rollup(d.net,d.ticker), years=rollup(d.net,d.den.dt.year),
               regime=rollup(d.net,regime,['up','down','flat','unknown']),
               clock=rollup(t.rezultat,clock,['0','1','2','3']),
               duration=rollup(t.rezultat,length,['0','1','2','open']))
    for k,v in row.items():
        if abs(math.fsum(v.values())-math.fsum(d.net))>2e-12:
            raise ValueError((key,k,math.fsum(v.values()),math.fsum(d.net)))
    SLICES[key]=row


def old_replay(folder,d):
    parts = []
    for t,b in MARKET.items():
        arrays = {}
        for k in ['time','position']:
            path = folder/f'{t}_{k}.npy'
            fingerprint(path)
            arrays[k] = np.load(path,allow_pickle=False)
        idx = pd.DatetimeIndex(arrays['time'])
        frame = b.loc[idx].copy()
        assert idx.equals(b.index) and idx.equals(frame.index) and idx.is_unique
        frame['position'] = arrays['position']
        frame = frame.rename_axis('vremya').reset_index()
        parts.append(contribution(frame))
        x = arrays['position']
        prev = np.r_[0.,x[:-1]]
        body = x*np.log(frame.close/frame.open)
        gap = prev*np.log(frame.open/frame.close.shift(fill_value=1.))
        fee = .0005*np.abs(x-prev)
        net = (gap+body+prev*.87*frame['div']-fee).groupby(idx.normalize()).sum()
        saved = d[d.ticker==t].set_index('den').net
        assert net.index.equals(saved.index)
        np.testing.assert_allclose(net,saved,rtol=0,atol=2e-12)
    return dict(zip(FIELDS,map(math.fsum,zip(*parts))))


def series(folder,label):
    parts = []
    for p in sorted(folder.glob(label+'_*_bar_book.parquet')):
        rows = period(read(p),'vremya')
        first = ~rows.den.duplicated()
        parts.append((rows.intrabar.sum(),rows.gap.sum(),rows.dividend.sum(),rows.gap[first].sum()))
    assert len(parts)==17
    return dict(zip(FIELDS,map(math.fsum,zip(*parts))))


def replay(key):
    root = ARCHIVE / 'diap_unit_replay_independent_01'
    match, = [e for e in events(root/'outcomes.jsonl')
              if e['status'] == 'SUCCESS' and e['rule'] == key]
    path = root / match['attempt_id']
    t = period(read(path/'sdelki.parquet'), 'vhod')
    k = max(1, round(.05*len(t))) if len(t) else 0
    chosen = t.nlargest(k, 'rezultat', keep='first')
    d = read(path/'dni.parquet')
    slice_book(key,d,t)
    return dict(summaries(d,chosen.rezultat), **old_replay(path,d))


def contribution(frame):
    if not frame.vremya.is_monotonic_increasing or frame.vremya.duplicated().any():
        raise ValueError('invalid timeline')
    period(frame, 'vremya')
    price = frame.open.to_numpy(float)
    last = frame.close.to_numpy(float)
    x = frame.position.to_numpy(float)
    old = np.roll(x, 1)
    old[0] = 0.
    use = frame.vremya.ge(START).to_numpy()
    first = frame.vremya.dt.normalize().diff().ne(pd.Timedelta(0)).to_numpy()
    jumps = old*np.log(price/np.roll(last, 1))
    body = x*np.log(last/price)
    div = old*.87*frame['div'].to_numpy(float)
    return [math.fsum(v[use]) for v in (body, jumps, div, first*jumps)]


def positions(folder, n):
    columns = ['vremya','open','close','div','position']
    if n < 107:
        parts = [contribution(read(p, columns)) for p in sorted(folder.glob('*_positions.parquet'))]
    else:
        frames = read(folder/'positions.parquet', columns+['ticker'])
        parts = [contribution(frame) for _,frame in frames.groupby('ticker', sort=True)]
    if len(parts) != 17:
        raise ValueError('17 position arrays required')
    return dict(zip(('body','gap','div','gapnight'),map(math.fsum, zip(*parts))))


def extract(n, label):
    key = f'C{n}:'+label
    if n < 103:
        return replay(key)
    root = ARCHIVE/f'diap_c{n}_independent_01'
    if n == 103:
        d = read(root/(label+'_days.parquet'))
        target = ARCHIVE/'diap_c103_book_journals_01'
        ranked = read(target/(label+'_series_ranking.parquet'))
        slice_book(key,d,ranked)
        return dict(summaries(d, ranked.loc[ranked.removed,'profit']), **series(target,label))
    if n < 107:
        folder = root/label/'primary'
        ranked = read(folder/'series_ranking.parquet')
        d = read(folder/'days.parquet')
        slice_book(key,d,ranked)
        result = summaries(d, ranked.loc[ranked.removed,'profit'])
    else:
        root = root/'selected'
        saved_name = label if n <= 110 else key
        success, = [x for x in events(root/'lifecycle.jsonl')
                    if x['status']=='SUCCESS' and x['name']==saved_name]
        manifest = root/success['manifest']
        fingerprint(manifest)
        assert HASHES[str(manifest.relative_to(ROOT))]==success['manifest_sha256']
        folder = manifest.parent/'primary'
        d = read(folder/'dni.parquet')
        slice_book(key,d,read(folder/'trades.parquet'))
        result = summaries(d, read(folder/'best5_selected.parquet').rezultat)
    return dict(result, **positions(folder, n))


def journal(status, **fields):
    with OUT.with_suffix('.jsonl').open('a') as f:
        f.write(json.dumps(dict(time=datetime.datetime.now().astimezone().isoformat(),
                                status=status, **fields))+'\n')
        f.flush()
        os.fsync(f.fileno())


def main(through):
    regimes()
    report = {}
    fingerprint(Path(__file__).resolve())
    for n in range(100,through+1):
        if n in (108,111):
            continue
        for strategy in ('S5','S6'):
            for i in range(1,4):
                name = f'{strategy}-{i}'
                key = f'C{n}:{name}'
                result = extract(n, name)
                if 'gap' in result:
                    total = math.fsum(result[k] for k in ('body','gap','div'))-result['fees']
                    if abs(total-result['net'])>2e-12:
                        raise ValueError((key, total, result['net']))
                report[key] = result
        print(n,len(report),flush=True)
    assert len(report)==6*(through-101)
    if through==120:
        return
    for target,data in [(OUT,report),(OUT.with_name('retro_check_slices.json'),SLICES),(OUT.with_suffix('.sha256.json'),HASHES)]:
        body = json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+'\n'
        if target.exists():
            if target.read_text()!=body:
                raise ValueError('immutable mismatch: '+str(target))
        else:
            with target.open('x') as out:
                out.write(body)
        print(target.name,hashlib.sha256(body.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--through', type=int, choices=(120,121), required=True)
    arg = parser.parse_args()
    journal('START', through=arg.through, source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    try:
        main(arg.through)
    except BaseException as e:
        journal('ERROR', failure=repr(e))
        raise
    journal('SUCCESS', through=arg.through)


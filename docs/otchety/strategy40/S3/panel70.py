"""Prepare and pin only the development panel before binding any candidate code."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import control_dev as c

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[3] / 'data/run/strategy40/s3-70'
PIN = HERE / 'INPUT70.json'
o = c.old


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def demand(ok, why):
    if not ok:
        raise ValueError(why)


def metadata(folder):
    files = ('h1', 'idx', 'rate', 's3h', 's4', 'u6')
    local = {name: digest(folder / (name + '.parquet')) for name in files}
    scripts = {Path(m.__file__).name: digest(Path(m.__file__)) for m in (o, o.D, o.D3, o.K, o.M, c.dv)}
    return dict(local=local, source=scripts, tickers=o.T, last='2021-12-30',
                events=digest(DEST.parent / 'references/s3_events.csv'),
                training_cache=digest(c.T011 / 'u6.parquet'))


def snapshot():
    mode = 'razrabotka'
    h = o.D3.read_hourly(mode)
    idx = o.D.read_imoex(mode)
    rate = o.D.read_rate(mode)
    ref = pd.read_parquet(o.SOURCE, filters=[('date', '<=', o.END)])
    s4 = o.s4()
    u6 = pd.read_parquet(c.T011 / 'u6.parquet')
    demand(u6.shape == (1765, 310) and len(u6.columns.levels[0]) == 155, 'incomplete U6')
    demand(all(x.max() <= o.END for x in (idx.index, rate.index, u6.index, ref.date, s4.date,
                                         h.datetime.dt.normalize())), 'cutoff')
    demand(h.datetime.dt.hour.between(10, 18).all() and (h.datetime == h.datetime.dt.floor('h')).all(),
           'unexpected time grid')
    demand(set(h.ticker) == set(o.T) and not h.duplicated(['datetime', 'ticker']).any(), 'universe')
    demand(np.isfinite(h[['open','high','low','close']]).all().all() and
           (h.low > 0).all() and (h.high >= h[['open','close']].max(axis=1)).all() and
           (h.low <= h[['open','close']].min(axis=1)).all(), 'invalid price')
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DEST.parent) as tmp:
        folder = Path(tmp) / 'panel'
        folder.mkdir()
        for name, df in dict(h1=h, idx=idx.to_frame('value'), rate=rate.to_frame('value'),
                             s3h=ref, s4=s4, u6=u6).items():
            df.to_parquet(folder / (name + '.parquet'))
        meta = metadata(folder)
        if PIN.exists():
            demand(json.loads(PIN.read_text()) == meta, 'reconstructed input differs')
        if DEST.exists():
            demand(metadata(DEST) == meta, 'local input differs')
        else:
            folder.rename(DEST)
        if not PIN.exists():
            with PIN.open('x') as out:
                json.dump(meta, out, sort_keys=True, indent=2)
                out.write('\n')
    print(len(h), 'H1, source and physical development panel pinned', digest(PIN))


def load():
    demand(metadata(DEST) == json.loads(PIN.read_text()), 'input pin')
    def read(name):
        return pd.read_parquet(DEST / (name + '.parquet'))
    with patch.object(o.D3, 'read_hourly', lambda _: read('h1')), \
            patch.object(o.D, 'read_imoex', lambda _: read('idx').value), \
            patch.object(o.D, 'read_rate', lambda _: read('rate').value), \
            patch.object(o, 'SOURCE', DEST / 's3h.parquet'), patch.object(o, 's4', lambda: read('s4')):
        f = c.fixed()
    demand(f.s4.equals(read('s4').astype({'date':'datetime64[ns]'})), 'S4 not identical')
    demand(np.array_equal(f.m.cal['H1'], f.ds.values), 'calendar')
    demand(np.isfinite(f.s4.iloc[:, 2:].to_numpy()).all(), 'S4 nonfinite')
    return f


def grid(f):
    n = len(f.ds) * 9
    ind = pd.DatetimeIndex(np.repeat(f.ds.values, 9)) + pd.to_timedelta(np.tile(np.arange(10,19), len(f.ds)), 'h')
    fields = {k:np.full((n, 17), np.nan) for k in ('o','h','l','c')}
    fields.update(div=np.zeros((n, 17)), k=np.zeros((n, 17), bool),
                  right=np.repeat(f.seat, 9, axis=0), end=np.arange(n)%9 == 8,
                  month=ind.to_period('M').asi8)
    for j,t in enumerate(o.T):
        b = f.m.bars['H1'][t]
        ix = ind.get_indexer(f.labels[t])
        demand((ix >= 0).all() and (np.diff(ix)>0).all(), 'H1 grid')
        for k in ('o','h','l','c'):
            fields[k][ix,j] = getattr(b,k)
        if b.div is not None:
            fields['div'][ix,j] = b.div
        v = pd.Series(f.signal[t][0], index=ix).reindex(np.arange(n)).ffill().fillna(0.)
        fields['k'][:,j] = v.to_numpy() > 0
    return fields


if __name__ == '__main__':
    snapshot()
    data = load()
    g = grid(data)
    print(len(data.ref), data.error, 'missing cells', int(np.isnan(g['o']).sum()))

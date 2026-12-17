"""Synthetic positive quarter joins; no raw/provider/NPZ/target payload readers."""
import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import a1_quotes840 as pipeline
from models_v2.gl3v.gibrid import a1_native840 as native, a1_kernel840 as kernel


def run():
    ds = np.arange(np.datetime64('2014-01-01'), np.datetime64('2017-01-01'), 3)
    frames = [pd.DataFrame(dict(ticker=name, date=pd.to_datetime(ds),
              rv=(1.+.2*np.sin(np.arange(len(ds))/3.))*(1+i/10.)))
              for i, name in enumerate(native.NAMES)]
    frame = pd.concat(frames, ignore_index=True)
    received, accesses = [], []

    def fake(records, tag, block_name, warm):
        period = pd.Period(block_name, freq='Q' if 'Q' in block_name else 'Y')
        start, end = np.datetime64(period.start_time, 'D'), np.datetime64(period.end_time, 'D')
        origins = ds[(ds >= start) & (ds <= end)][:3]
        if warm:
            assert sum(block_name in k for k, _ in received) == 3
        accesses.append((block_name, warm))
        output = []
        for h in native.H:
            row = dict(key=f'{tag}_{block_name}_{h}', s=origins.copy(),
                       LJ=np.ones((len(origins), 17)), source_sha='1'*64)
            if warm:
                where = np.searchsorted(ds, origins)+h
                target = ds[where]
                row.update(v=np.broadcast_to(target[:, None], (len(origins), 17)).copy(),
                           mask=np.broadcast_to((target <= end)[:, None], (len(origins), 17)).copy())
            output.append(row)
        return output

    previous = pipeline.native_block
    pipeline.native_block = fake
    try:
        stream = pipeline.replay(frame, 'full', 2016, {})
        for _ in range(6):
            key, arrays = next(stream)
            received.append((key, arrays))
        stream.close()
    finally:
        pipeline.native_block = previous
    assert accesses == [('2015Q1', False), ('2015Q1', True), ('2015Q2', False)]
    for first, later in zip(received[:3], received[3:]):
        key, old = first
        _, new = later
        assert len(new['train_s']) > 0 and len(old['train_s']) == 0
        for row in range(len(new['train_s'])):
            i, at = new['train_i'][row], new['train_row'][row]
            assert str(new['train_key'][row]) == key
            np.testing.assert_array_equal(new['train_x'][row], old['query_x'][at, i])
            assert new['train_quote_sha'][row] == old['query_quote_sha'][at, i]
            assert new['train_LJ'][row] == old['query_LJ'][at, i]
        assert (new['train_v'][:, 2] < new['cut']).all()
        assert not new['potential']  # Three legal rows/name, not fabricated22.
    raw = received[0][1]
    model = {k.removeprefix('process_kernel_'): v for k, v in raw.items() if k.startswith('process_kernel_')}
    np.testing.assert_allclose(kernel.issue(model, 0, 1, .7, 1.)[0],
                               kernel.issue(model, 0, 11, .7, 1.)[0], atol=1e-12, rtol=0.)
    print('PASS: synthetic2quarters/6keys, positive immutable teachers, issue-before-mask, coldhonest, C-agecollapse; historicalreads0')


if __name__ == '__main__':
    run()

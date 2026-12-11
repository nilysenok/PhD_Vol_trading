"""Pure selected-array evidence, without raw-file access or date expansion."""
import hashlib
import pandas as pd
from c102_provenance import digest
from c107_book import prepare_market_boundary


def input_proof(market):
    market = prepare_market_boundary(market)
    frames = {}
    for ticker, raw in sorted(market['bary'].items()):
        columns = [key for key in ('vremya', 'den', 'open', 'high', 'low', 'close',
            'volume', 'div', 'zapret_div', 'i_setki', 'i_dnya') if key in raw]
        value = raw[columns].reset_index(drop=True)
        frames[ticker] = dict(rows=len(value), columns=list(value.columns),
            dtypes=[str(x) for x in value.dtypes], value_sha256=digest(value),
            time_sha256=hashlib.sha256(pd.DatetimeIndex(value.vremya).asi8.astype('<i8').tobytes()).hexdigest())
    rate = market['stavka']
    return dict(frames=frames, calendar_sha256=digest(pd.DatetimeIndex(market['dni'])),
        calendar_name=pd.DatetimeIndex(market['dni']).name, annual_rate_sha256=digest(rate),
        annual_rate_schema=dict(name=rate.name, index_name=rate.index.name,
                                dtype=str(rate.dtype), index_dtype=str(rate.index.dtype)))


def verify_input_proof(positions, proof, *, rates=None, calendar=None):
    if set(positions.ticker.unique()) != set(proof['frames']):
        raise ValueError('Saved selected ticker coverage differs')
    for ticker, frame in positions.groupby('ticker', sort=False):
        expected = proof['frames'][ticker]
        value = frame.sort_values('bar')[expected['columns']].reset_index(drop=True)
        if (len(value) != expected['rows'] or [str(x) for x in value.dtypes] != expected['dtypes']
                or digest(value) != expected['value_sha256']):
            raise ValueError('Saved selected raw values/schema differ from input proof')
    if rates is None or calendar is None:
        raise ValueError('Saved selected proof requires rate and calendar readback')
    schema = proof['annual_rate_schema']
    if str(rates.rate.dtype) != schema['dtype'] or str(pd.DatetimeIndex(rates.date).dtype) != schema['index_dtype']:
        raise ValueError('Saved rate/index dtypes differ from selected rate schema')
    reconstructed = pd.Series(rates.rate.to_numpy(),
        index=pd.DatetimeIndex(rates.date).rename(schema['index_name']), name=schema['name'])
    dates = pd.DatetimeIndex(calendar.date).rename(proof['calendar_name'])
    if digest(reconstructed) != proof['annual_rate_sha256'] or digest(dates) != proof['calendar_sha256']:
        raise ValueError('Saved selected rate/calendar values or schema differ')

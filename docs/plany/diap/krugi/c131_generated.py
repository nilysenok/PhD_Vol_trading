"""Small deterministic C131 integration inputs; no readers or trading callbacks."""
import numpy as np
import pandas as pd
from c112_independent_fixtures import TICKERS


def schedule():
    """Twenty-five warm dates plus two independent five-day blocks per R year."""
    result = {d: None for d in pd.bdate_range('2014-10-01', periods=25)}
    for year in range(2015, 2022):
        for k, day in enumerate(pd.bdate_range(f'{year}-01-05', periods=10)):
            result[day] = (2 * (year - 2015) + k // 5, k % 5)
    return result


def signs(scenario):
    """T,L,R,O; includes each directional disagreement, without a model."""
    return ((1, 0, 0, 0), (0, 1, 1, 1),
            (1, 1, 0, 1), (0, 0, 1, 0))[scenario % 4]


def raw(ticker, kind):
    rows = []
    scale = 1. + TICKERS.index(ticker) * .01
    for day, state in schedule().items():
        for minute in range(600, 1140, 10):
            opened = closed = 100.
            volume = 1000. if minute == 600 else 10.
            if kind == 'positive' and state is not None:
                scenario, phase = state
                t, left, right, old = signs(scenario)
                if phase < 4 and minute % 60 == 50:
                    vote = {13: left, 14: old if phase < 2 else t,
                            15: right}.get(minute // 60)
                    if vote is not None:
                        closed += .5 if vote else -.5
                if phase == 4:
                    if minute == 830:
                        opened = closed = 20.
                    elif minute == 840:
                        opened, closed = 30., 100.
                    elif minute >= 950:
                        opened = closed = 180. if minute < 1060 else 185.
                        if minute == 950:
                            volume = 300.
            rows.append(dict(vremya=day + pd.Timedelta(minutes=minute),
                open=opened * scale, high=(max(opened, closed) + 1.) * scale,
                low=(min(opened, closed) - 1.) * scale, close=closed * scale,
                volume=volume, div=0., zapret_div=False))
    return pd.DataFrame(rows)


def boundary(template, basket):
    """Match prior raw boundary, retaining all four derived input fields."""
    from c103_inputs import normalize
    grid = pd.DatetimeIndex(sorted(set().union(*(set(b.vremya) for b in basket.values()))))
    calendar = grid.normalize().unique()
    bars = {}
    for ticker, frame in basket.items():
        frame = normalize(frame)
        frame['i_setki'] = grid.searchsorted(frame.vremya).astype(np.int64)
        frame['i_dnya'] = calendar.searchsorted(frame.den).astype(np.int64)
        bars[ticker] = frame
    return dict(template, bary=bars, bumagi=list(TICKERS), setka=grid, dni=calendar)


def _markets(kind):
    from c105_independent_synthetic import rate_markets
    from c110_independent_fixtures import nominal
    from c112_generated import enrich
    full, standard, original, sources = rate_markets(nominal())
    dates = pd.date_range('2014-01-01', '2021-12-30')
    evidence = {}
    for label in ('base', 'adjusted'):
        steps = sources[f'rate_{label}_nominal']
        evidence[f'rate_{label}_nominal'] = steps.copy()
        evidence[f'rate_{label}_calendar'] = steps.reindex(steps.index.union(dates)).ffill().reindex(dates)
    basket = {ticker: raw(ticker, kind) for ticker in TICKERS}
    out = []
    for label, template in (('adjusted', full), ('adjusted', standard), ('base', original)):
        template = dict(template, stavka=evidence[f'rate_{label}_calendar'].copy(),
                        c105_rate_evidence={k: v.copy() for k, v in evidence.items()})
        out.append(boundary(template, basket))
    return out[0], enrich(out[1]), enrich(out[2])


def demo(kind):
    """Return full, STANDARD, original and injected literal control descriptors."""
    if kind not in ('cash', 'positive'):
        raise ValueError('C131 generated kind must be cash or positive')
    return (*_markets(kind), _descriptors())


def _descriptors():
    """The one approved literal metadata file, never a registry or archive."""
    import hashlib
    import json
    from pathlib import Path
    payload = Path(__file__).with_name('c131_generated_descriptors.json').read_bytes()
    expected = '0205b070e2dafff65868fd876640c17fa2360c0be0e726ef1ae1af4f2e2c6207'
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError('C131 generated literal descriptors changed')
    return json.loads(payload)

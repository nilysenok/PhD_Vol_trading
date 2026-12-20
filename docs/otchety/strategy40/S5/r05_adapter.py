"""Input-only C105 reconstruction. No paths to historical prices or archives."""
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
DIAP = PROJECT.parent / 'PhD_Vol_trading_gl3v_diap'
SOURCE = DIAP / 'docs/plany/diap/krugi'
FINANCE = DIAP / 'scripts/diap'
PAPERS = tuple('AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split())
START = pd.Timestamp('2014-01-01')
TRADE = pd.Timestamp('2015-01-01')
END = pd.Timestamp('2021-12-30')
LIMIT = END + pd.Timedelta(days=1)
STEP = pd.Timedelta(minutes=10)
PRICES = ['open', 'high', 'low', 'close']
BARS = ['ticker', 'vremya', *PRICES, 'volume']
RATES = ('rate_base_nominal', 'rate_adjusted_nominal', 'rate_base_calendar', 'rate_adjusted_calendar')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def bind():
    for path in (FINANCE, SOURCE):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import c_dannye as data
    import c_dividendy as dividends
    import c105_inputs as inputs
    import c103_units as units
    import c105_rates as rates
    for module, folder in ((data, FINANCE), (dividends, FINANCE), (inputs, SOURCE),
                           (units, SOURCE), (rates, SOURCE)):
        require(Path(module.__file__).resolve().parent == folder, 'unexpected module origin')
    require(tuple(data.BUMAGI) == PAPERS, 'changed fixed17')
    return data, dividends, inputs, units, rates


@dataclass(frozen=True)
class Selected:
    """Already bounded inputs, prior to C103 and C105 adjustments."""
    original_raw: pd.DataFrame
    original_dividends: pd.DataFrame
    index_days: pd.Series
    index_bars: pd.Series
    rate_base_nominal: pd.Series
    raw_calendar: pd.Series


def check_times(times, label, *, calendar=False, m10=False):
    require(isinstance(times, pd.DatetimeIndex) and times.tz is None and len(times)
            and not times.hasnans and times.is_unique and times.is_monotonic_increasing,
            label + ' time order')
    require(times[-1] < LIMIT, label + ' beyond R')
    if calendar:
        require(times.equals(times.normalize()), label + ' midnight')
    if m10:
        require(times[0] >= START and times[-1] + STEP <= LIMIT and
                ((times[1:] - times[:-1]) >= STEP).all(), label + ' overlapping M10 or boundary')
        require(set(times.year) == set(range(2014, 2022)), label + ' incomplete years')


def check_prices(x):
    require(list(x) == BARS and set(x.ticker) == set(PAPERS), 'price schema or fixed17')
    require(all(x[k].dtype.kind in 'iuf' for k in PRICES + ['volume']), 'price type')
    require(x.vremya.dtype.kind == 'M' and x.vremya.dt.tz is None, 'naive Moscow time')
    for ticker, frame in x.groupby('ticker', sort=False):
        check_times(pd.DatetimeIndex(frame.vremya), ticker, m10=True)
    require(np.isfinite(x[PRICES + ['volume']].to_numpy()).all() and (x.low > 0).all()
            and (x.volume >= 0).all() and (x.low <= np.minimum(x.open, x.close)).all()
            and (np.maximum(x.open, x.close) <= x.high).all(), 'OHLCV domain')


def check_selected(selected):
    check_prices(selected.original_raw)
    div = selected.original_dividends
    require(list(div) == ['ticker', 'last_cum', 'dps'] and not div.isna().any().any()
            and div.last_cum.dtype.kind == 'M' and div.last_cum.dt.tz is None
            and (div.last_cum == div.last_cum.dt.normalize()).all() and (div.last_cum <= END).all()
            and np.isfinite(div.dps).all() and (div.dps > 0).all(), 'dividend schema, date or DPS')
    for label in ('index_days', 'index_bars', 'rate_base_nominal', 'raw_calendar'):
        series = getattr(selected, label)
        require(isinstance(series, pd.Series) and series.dtype == np.dtype('float64')
                and np.isfinite(series).all(), label + ' type or finite values')
        check_times(series.index, label, calendar=label != 'index_bars')
    bars = selected.index_bars
    require((bars > 0).all() and (bars.index.dayofweek < 5).all()
            and (bars.index.hour >= 10).all() and (bars.index.hour < 19).all(),
            'index outside STANDARD')
    daily = bars.groupby(bars.index.normalize()).last()
    require(daily.equals(selected.index_days), 'daily index mismatch')
    nominal = selected.rate_base_nominal
    cal = selected.raw_calendar.loc[START:END]
    require(nominal.index[0] == START and cal.index.equals(pd.date_range(START, END)),
            'base rate coverage')
    require(nominal.reindex(cal.index, method='ffill').equals(cal), 'nominal/calendar disagreement')


def validate_view(market, mode):
    raw = market['bary']
    require(set(raw) == set(PAPERS) and tuple(market['bumagi']) == PAPERS and market['tf'] == 'M10'
            and market['rezhim'] == 'razrabotka' and market['konec'] == END, 'market contract')
    grid = pd.DatetimeIndex(np.unique(np.concatenate([b.vremya.to_numpy() for b in raw.values()])))
    dates = grid.normalize().unique()
    require(market['setka'].equals(grid) and market['dni'].equals(dates), 'calendar union')
    require(market['stavka'].index.equals(pd.date_range(dates[0], END))
            and np.isfinite(market['stavka']).all(), 'financial calendar')
    for paper, b in raw.items():
        times = pd.DatetimeIndex(b.vremya)
        check_times(times, paper, m10=True)
        if mode != 'full':
            require(((times.hour >= 10) & (times.hour < 19) & (times.dayofweek < 5)).all(),
                    'STANDARD session')
        require(pd.DatetimeIndex(b.den).equals(times.normalize())
                and np.array_equal(b.i_setki, grid.searchsorted(times))
                and np.array_equal(b.i_dnya, dates.searchsorted(b.den)), 'address mismatch')
        require(b.zapret_div.dtype.kind == 'b' and np.isfinite(b['div']).all()
                and (b['div'] >= 0).all(), 'dividend frame')


def assemble(selected):
    """Pure market reconstruction with only the frozen methods and action documents."""
    check_selected(selected)
    data, dv, inputs, units, rates = bind()
    raw = selected.original_raw.sort_values(['ticker', 'vremya']).reset_index(drop=True)
    original = selected.original_dividends.sort_values(['ticker', 'last_cum']).reset_index(drop=True)
    actions, fixes = units.load_actions(), rates.load_actions()
    nominal = selected.rate_base_nominal.copy()
    normal = pd.concat([units.adjust_bars(frame, ticker, actions)
                        for ticker, frame in raw.groupby('ticker', sort=True)], ignore_index=True)
    check_prices(normal)
    sources = dict(original_raw=raw, normalized_raw=normal, original_dividends=original,
                   normalized_dividends=units.adjust_dividends(original, actions), unit_actions=actions,
                   index_days=selected.index_days.copy(), index_bars=selected.index_bars.copy(),
                   rate_base_nominal=nominal, rate_adjusted_nominal=rates.adjust_nominal(nominal, fixes),
                   rate_actions=fixes, rate_view_proof=rates.proof(fixes))
    views = inputs.assemble_views(sources, data, dv, END)
    for frame, tag in zip(views[:3], ('full', 'standard', 'original')):
        validate_view(frame, tag)
    return views


def fingerprints(views):
    """Mirrors c104_provenance and c110_provenance without any historical file access."""
    from c102_provenance import digest
    from c110_spec import SOURCE_FIELDS
    full, standard, original, sources = views
    fields = {t: b[list(SOURCE_FIELDS)] for t, b in sorted(full['bary'].items())}
    markets = {name: digest({k: v for k, v in view.items() if k != 'klyuch'})
               for name, view in zip(('full_market', 'standard_market', 'original_standard_market'),
                                     (full, standard, original))}
    return dict(markets, selected_sources={k: digest(v) for k, v in sorted(sources.items())},
                candidate_raw_digest=digest(fields),
                rate_view=dict(sources['rate_view_proof'],
                               selected_hashes={k: digest(sources[k]) for k in RATES}))


def compare_input_proofs(observed, provenance):
    for name in ('selected_sources', 'full_market', 'standard_market', 'original_standard_market',
                 'candidate_raw_digest', 'rate_view'):
        require(name in observed and observed[name] == provenance.get(name), 'C118 mismatch ' + name)


def match_both_roles(views, records):
    """No archives opened here. Validate two already authorized, unmodified manifest bytes."""
    from c124_reference import PINS
    import hashlib
    observed = fingerprints(views)
    require(set(records) == set(PINS), 'both C118 roles required')
    for role, raw in records.items():
        require(hashlib.sha256(raw).hexdigest() == PINS[role][0], 'C118 provenance pin')
        provenance = json.loads(raw)['provenance']
        require(provenance['role'] == role and provenance['round'] == 'C118', 'C118 role')
        compare_input_proofs(observed, provenance)
    return observed

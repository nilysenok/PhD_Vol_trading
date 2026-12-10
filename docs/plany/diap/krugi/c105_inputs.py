"""Explicit bounded C105 loader; never called before parent GO + synthetic.

Nominal correction precedes the unchanged calendar/financial converter.
All original and normalized market objects have independent ownership.
"""
import copy
from pathlib import Path
import sys
import pandas as pd
from c103_inputs import normalize
from c105_rates import adjust_nominal, asof_values, load_actions, proof, VIEW, BASE_VERSION

ROOT = Path(__file__).resolve().parents[4]


def nominal_views(data, end, start=pd.Timestamp('2014-01-01')):
    steps = pd.concat([data._shagi_cbr(data.PUTI['stavka_cbr'], end),
                       data._shagi_csv(data.PUTI['stavka'], end)]).sort_index()
    if not steps.index.is_unique:
        raise ValueError('Ambiguous duplicate nominal rate steps')
    # Select exactly the development calendar and its causal initial value.
    nominal = steps[(steps.index >= start)&(steps.index <= end)].copy()
    nominal.loc[start] = asof_values(steps, [start])[0]
    nominal = nominal.sort_index()
    actions = load_actions()
    corrected = adjust_nominal(nominal, actions)
    return nominal, corrected, actions


def bounded_sources(data, dividends_module, index_module, end):
    import csv
    import pyarrow.parquet as pq
    from c103_units import adjust_bars, adjust_dividends, load_actions as unit_actions
    pieces = []
    for ticker in data.BUMAGI:
        table = pq.read_table(data.PUTI['M10']/f'{ticker}.parquet',
            columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'],
            filters=[('timestamp', '>=', pd.Timestamp('2014-01-01')),
                     ('timestamp', '<', end+pd.Timedelta(days=1))]).to_pandas()
        table = table.rename(columns={'timestamp': 'vremya'})
        table['ticker'] = ticker
        pieces.append(table[['ticker', 'vremya', 'open', 'high', 'low', 'close', 'volume']])
    original = pd.concat(pieces, ignore_index=True).sort_values(['ticker', 'vremya']).reset_index(drop=True)
    units = unit_actions()
    normal = pd.concat([adjust_bars(part, ticker, units) for ticker, part in
                       original.groupby('ticker', sort=True)], ignore_index=True)
    records = []
    with Path(data.PUTI['dividendy']).open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['godna_korr'] == '1' and pd.Timestamp(row['last_cum_date']) <= end:
                records.append(dict(ticker=str(row['ticker']), last_cum=pd.Timestamp(row['last_cum_date']),
                                    dps=float(row['dps_v_cenah'])))
    div = pd.DataFrame(records, columns=['ticker', 'last_cum', 'dps'])
    div = div.sort_values(['ticker', 'last_cum']).reset_index(drop=True)
    adjusted_div = adjust_dividends(div, units)
    nominal, adjusted, actions = nominal_views(data, end)
    return dict(original_raw=original, normalized_raw=normal,
        original_dividends=div, normalized_dividends=adjusted_div, unit_actions=units,
        index_days=data.chitat_imoex(data.PUTI['imoex'], end),
        index_bars=index_module.chitat(data.PUTI['imoex'], end),
        rate_base_nominal=nominal, rate_adjusted_nominal=adjusted,
        rate_actions=actions, rate_view_proof=proof(actions))


def assemble_views(sources, data, dividends_module, end):
    start = pd.Timestamp('2014-01-01')
    base = data._v_kalendar(sources['rate_base_nominal'], start, end)
    adjusted = data._v_kalendar(sources['rate_adjusted_nominal'], start, end)
    sources['rate_base_calendar'], sources['rate_adjusted_calendar'] = base.copy(), adjusted.copy()
    first_raw_day = sources['normalized_raw'].vremya.min().normalize()
    base_market = base[base.index >= first_raw_day].copy()
    adjusted_market = adjusted[adjusted.index >= first_raw_day].copy()
    args = dict(tf='M10', rezhim='razrabotka', konec=end, indeks=sources['index_bars'])
    original = data.sobrat_rynok(sources['original_raw'], sources['index_days'], base_market,
        dividendy=sources['original_dividends'], **args)
    standard = data.sobrat_rynok(sources['normalized_raw'], sources['index_days'], adjusted_market,
        dividendy=sources['normalized_dividends'], **args)
    bars = {}
    for ticker, part in sources['normalized_raw'].groupby('ticker', sort=True):
        b = normalize(part.drop(columns='ticker'))
        div = sources['normalized_dividends']
        bars[ticker] = dividends_module.dobavit_stolbcy(b, div[div.ticker == ticker])
    raw = sources['normalized_raw']
    full = {k: copy.deepcopy(v) for k, v in standard.items() if k not in ('bary', 'setka', 'dni')}
    full.update(bary=bars, setka=pd.DatetimeIndex(sorted(set(raw.vremya))),
                dni=pd.DatetimeIndex(sorted(set(raw.vremya.dt.normalize()))))
    full['stavka'] = data._v_kalendar(adjusted.copy(), full['dni'][0], end).copy(deep=True)
    for b in bars.values():
        b['i_setki'] = full['setka'].searchsorted(b.vremya).astype('int64')
        b['i_dnya'] = full['dni'].searchsorted(b.den).astype('int64')
    for market, view in ((original, BASE_VERSION), (standard, VIEW), (full, VIEW)):
        market['c105_rate_view'] = view
        market['stavka'] = market['stavka'].copy(deep=True)
        market['c105_rate_evidence'] = {key: sources[key].copy(deep=True) for key in
            ('rate_base_nominal', 'rate_adjusted_nominal', 'rate_base_calendar', 'rate_adjusted_calendar')}
        market['c105_rate_proof'] = copy.deepcopy(sources['rate_view_proof'])
    sources['rate'] = adjusted.copy()
    return full, standard, original, sources


def load_markets():
    folder = str(ROOT/'scripts/diap')
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import c_dannye as data
    import c_dividendy as dividends
    import c_indeks as index
    end = pd.Timestamp('2021-12-30')
    sources = bounded_sources(data, dividends, index, end)
    return assemble_views(sources, data, dividends, end)

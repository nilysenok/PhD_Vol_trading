"""Independent C108 contract book, inherited own C107 financial formulas; no native I/E."""
import numpy as np
import pandas as pd

WINDOW = (pd.Timestamp('2015-01-01'), pd.Timestamp('2021-12-30'))


def _bars(raw, position):
    x = np.asarray(position, float)
    previous = np.concatenate(([0.], x[:-1]))
    opens, closes = raw['open'].to_numpy(float), raw['close'].to_numpy(float)
    prior_close = np.concatenate(([opens[0]], closes[:-1]))
    dividend = raw['div'].to_numpy(float) if 'div' in raw else np.zeros(len(x))
    gap = previous * np.log(opens / prior_close)
    body = x * np.log(closes / opens)
    g = (gap + previous*.87*dividend) + body
    turnover = np.abs(x - previous)
    return x, previous, g, turnover


def _one(ticker, raw, position):
    x, previous, g, turnover = _bars(raw, position)
    dates = pd.DatetimeIndex(raw['vremya']).normalize()
    starts = np.concatenate(([0], np.flatnonzero(dates[1:] != dates[:-1]) + 1))
    counts = np.diff(np.concatenate((starts, [len(x)])))
    daily = pd.DataFrame(dict(ticker=ticker, den=dates[starts],
        net=np.add.reduceat(g, starts)-.0005*np.add.reduceat(turnover, starts),
        eksp=np.maximum(np.add.reduceat(abs(x), starts)/counts, abs(previous[starts])),
        vhody=np.add.reduceat(((x != 0) & (previous == 0)).astype(int), starts),
        oborot=np.add.reduceat(turnover, starts),
        komissiya=.0005*np.add.reduceat(turnover, starts)))
    positions = raw.copy().reset_index(drop=True)
    positions['ticker'], positions['bar'], positions['position'] = ticker, np.arange(len(x)), x
    positions['den'] = dates
    chosen = np.flatnonzero(turnover)
    ledger = pd.DataFrame(dict(ticker=ticker, bar=chosen,
        timestamp=raw.iloc[chosen]['vremya'].to_numpy(), old_x=previous[chosen],
        x=x[chosen], delta_x=x[chosen]-previous[chosen], fee=.0005*turnover[chosen], reason='transition'))
    entries = np.flatnonzero((x != 0) & (previous == 0))
    exits = np.flatnonzero((x == 0) & (previous != 0))
    cumulative = np.concatenate(([0.], np.cumsum(g-.0005*turnover)))
    trades = []
    for i, entry in enumerate(entries):
        exit_bar = int(exits[i]) if i < len(exits) else len(x)
        last = min(exit_bar, len(x)-1)
        trades.append(dict(ticker=ticker, vhod=raw.iloc[entry]['vremya'],
            vyhod=raw.iloc[last]['vremya'] if exit_bar < len(x) else pd.NaT,
            storona='long', ves=x[entry], cena_vhoda=raw.iloc[entry]['open'],
            cena_vyhoda=raw.iloc[last]['open'] if exit_bar < len(x) else np.nan,
            barov=exit_bar-entry, rezultat=cumulative[last+1]-cumulative[entry],
            prichina='' if exit_bar < len(x) else 'otkryta'))
    return positions, daily, ledger, trades


def best5_tables(days, trades):
    eligible = trades.loc[(trades['vhod'] >= WINDOW[0]) &
                          (trades['vhod'] < WINDOW[1]+pd.Timedelta(days=1))]
    ranked = eligible.sort_values(['rezultat', 'vhod', 'ticker'],
                                  ascending=[False, True, True], kind='stable').copy()
    count = min(len(ranked), max(1, round(.05*len(ranked)))) if len(ranked) else 0
    ranked['rank'] = np.arange(1, len(ranked)+1)
    ranked['removed'] = ranked['rank'] <= count
    selected, reduced = ranked.head(count).copy(), days.copy()
    last = days.groupby('ticker')['den'].max()
    selected['deduction_day'] = pd.to_datetime(selected['vyhod']).dt.normalize()
    selected['deduction_day'] = selected['deduction_day'].fillna(selected['ticker'].map(last))
    for _, trade in selected.iterrows():
        mask = (reduced['ticker'] == trade['ticker']) & (reduced['den'] == trade['deduction_day'])
        if mask.sum() != 1:
            raise ValueError('W5 missing or duplicate financial day')
        reduced.loc[mask, 'net'] -= trade['rezultat']
    return dict(best5_ranking=ranked.reset_index(drop=True),
                best5_selected=selected.reset_index(drop=True), best5_reduced_days=reduced)


def assemble(market, positions):
    if len(positions) != 17:
        raise ValueError('fixed17 required')
    if any(not np.isfinite(np.asarray(x)).all() or np.min(x)<0 or np.max(x)>1 for x in positions.values()):
        raise ValueError('finite long-only fractional contract')
    pieces = [_one(t, market['bary'][t], positions[t]) for t in market['bumagi']]
    columns = ['ticker', 'vhod', 'vyhod', 'storona', 'ves', 'cena_vhoda',
               'cena_vyhoda', 'barov', 'rezultat', 'prichina']
    trades = pd.DataFrame([row for piece in pieces for row in piece[3]], columns=columns)
    trades['trade_id'] = np.arange(len(trades))
    days = pd.concat([piece[1] for piece in pieces], ignore_index=True)
    tables = dict(positions=pd.concat([piece[0] for piece in pieces], ignore_index=True),
                  dni=days, trades=trades,
                  ledger=pd.concat([piece[2] for piece in pieces], ignore_index=True),
                  events=pd.DataFrame(columns=['ticker', 'signal_time']),
                  rate=pd.DataFrame(dict(date=market['stavka'].index, rate=market['stavka'].values)))
    tables.update(best5_tables(days, trades))
    return tables


def score_result(result, strategy):
    from c108_independent_metrics import metrics
    return {name: metrics(view['market'], view['tables'], strategy)
            for name, view in result['views'].items()}

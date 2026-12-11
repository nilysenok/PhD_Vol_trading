"""Independent whole-frame isolated campaign reducer, synthetic/saved arrays only."""
import numpy as np
import pandas as pd
from c107_independent_fit import target_ticks


def _daily_rows(dates, x, old_x, gap, body, div, fees):
    n = len(x)
    components = (gap, body, div, fees)
    firsts = np.concatenate(([0], np.flatnonzero(dates[1:] != dates[:-1]) + 1))
    lasts = np.concatenate((firsts[1:] - 1, [n - 1]))
    rows = {}
    for first, last in zip(firsts, lasts):
        sl = slice(first, last + 1)
        money = np.add.reduceat(((gap + div) + body)[sl], [0])[0]
        fee = np.add.reduceat(fees[sl], [0])[0]
        exposure = max(float(np.mean(np.abs(x[sl]))), float(abs(old_x[first])))
        rows[dates[first]] = [float(money - fee), exposure,
                              *[float(np.add.reduceat(c[sl], [0])[0]) for c in components]]
    return rows


def unit_excess(raw, global_calendar, annual_rates, entry, exit, *, campaign_id=None):
    if not 0 <= entry < exit < len(raw):
        raise ValueError('invalid campaign interval')
    times = pd.DatetimeIndex(raw['vremya'])
    dates = times.normalize()
    if not times.is_monotonic_increasing or times.has_duplicates:
        raise ValueError('unordered or duplicate bars')
    calendar = pd.DatetimeIndex(global_calendar)
    if calendar.has_duplicates or not calendar.is_monotonic_increasing:
        raise ValueError('invalid global calendar')
    if not dates.isin(calendar).all():
        raise ValueError('own dates missing from global calendar')
    n = len(raw)
    x = np.zeros(n, dtype=float)
    x[entry:exit] = 1.
    old_x = np.concatenate(([0.], x[:-1]))
    opens = raw['open'].to_numpy(dtype=float)
    closes = raw['close'].to_numpy(dtype=float)
    if not np.isfinite(opens).all() or not np.isfinite(closes).all():
        raise ValueError('invalid prices')
    if min(opens.min(), closes.min()) <= 0:
        raise ValueError('nonpositive prices')
    previous_close = np.concatenate(([opens[0]], closes[:-1]))
    dividends = raw['div'].to_numpy(dtype=float) if 'div' in raw else np.zeros(n)
    gap = old_x * np.log(opens / previous_close)
    body = x * np.log(closes / opens)
    div = .87 * old_x * dividends
    fees = .0005 * np.abs(x - old_x)
    # Full-frame reference deliberately does not slice at entry/window start.
    rows = _daily_rows(dates, x, old_x, gap, body, div, fees)
    selected = calendar[(calendar >= dates[entry]) & (calendar <= dates[exit])]
    result = []
    total = nominal = cost = 0.
    for day in selected:
        i = calendar.get_loc(day)
        delta = (day - calendar[i - 1]).days if i else 1
        rate = float(annual_rates.loc[day])
        net, exposure, pg, pb, dv, fee = rows.get(day, [0.] * 6)
        rf_unit = (rate / 365) * delta
        rf_cost = exposure * rf_unit
        excess = net - rf_cost
        total += excess
        nominal += net
        cost += rf_cost
        result.append(dict(den=day, net=net, eksp=exposure, calendar_gap=delta,
                           annual_rate=rate, rf_unit=rf_unit, rf_cost=rf_cost,
                           excess=excess, price_gap=pg, price_body=pb,
                           dividend=dv, fee=fee))
    return dict(y_exc=total, nominal=nominal, rf_cost=cost,
                ticks=target_ticks([total])[0], entry_bar=entry, exit_bar=exit,
                label_end=dates[exit] + pd.Timedelta(days=1),
                days=pd.DataFrame(result), ledger=pd.DataFrame(dict(
                    bar=np.arange(n), timestamp=times, old_x=old_x, x=x, fee=fees)))


def window_excess(raw, global_calendar, annual_rates, entry, exit, *, campaign_id=None):
    times = pd.DatetimeIndex(raw['vremya'])
    first, last = times[entry].normalize(), times[exit].normalize()
    start = max(0, int(times.searchsorted(first))-1)
    end = int(times.searchsorted(last+pd.Timedelta(days=1)))
    result = unit_excess(raw.iloc[start:end].reset_index(drop=True), global_calendar,
                         annual_rates, entry-start, exit-start, campaign_id=campaign_id)
    result.update(entry_bar=entry, exit_bar=exit, window_start=start, window_end=end)
    result['ledger']['bar'] += start
    return result

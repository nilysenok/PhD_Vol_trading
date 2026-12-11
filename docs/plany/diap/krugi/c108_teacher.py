"""Isolated whole-campaign UNIT EXCESS teacher, not actual strategy PnL."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from c108_models import target_ticks


def finance():
    folder = str(Path(__file__).resolve().parents[4]/'scripts/diap')
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import c_ispolnenie as implementation
    return implementation


def local_window(raw, entry, exit):
    if not 0 <= entry < exit < len(raw):
        raise ValueError('Teacher needs observed entry<exit positional bars')
    times = raw.vremya.to_numpy(dtype='datetime64[ns]')
    first, last = pd.Timestamp(times[entry]).normalize(), pd.Timestamp(times[exit]).normalize()
    start = max(0, int(times.searchsorted(first.to_datetime64()))-1)
    end = int(times.searchsorted((last+pd.Timedelta(days=1)).to_datetime64()))
    local = raw.iloc[start:end].copy().reset_index(drop=True)
    local['vremya'] = pd.to_datetime(local.vremya)
    local['den'] = local.vremya.dt.normalize()
    position = np.zeros(len(local), dtype=np.float64)
    position[entry-start:exit-start] = 1.
    return local, position, start, end, first, last


def daily_unit(local, position):
    implementation = finance()
    daily = implementation.v_dni(local, position).set_index('den')
    o, c = local.open.to_numpy(float), local.close.to_numpy(float)
    previous = np.r_[0., position[:-1]]
    prior_close = np.r_[np.nan, c[:-1]]
    with np.errstate(divide='ignore', invalid='ignore'):
        gap = np.where(previous != 0, previous*np.log(o/prior_close), 0.)
        body = np.where(position != 0, position*np.log(c/o), 0.)
    dividend = local['div'].to_numpy(float) if 'div' in local else np.zeros(len(local))
    taxed = previous*implementation.NALOG_K*dividend
    fee = implementation.KOMISSIYA*np.abs(position-previous)
    dates = local.den.to_numpy()
    first = np.flatnonzero(np.r_[True, dates[1:] != dates[:-1]])
    for key, value in dict(price_gap=gap, price_body=body, dividend=taxed, fee=fee).items():
        daily[key] = np.add.reduceat(value, first)
    if not np.isfinite(daily.to_numpy(float)).all():
        raise ValueError('Nonfinite selected isolated teacher financial book')
    return daily


def calendar_cost(calendar, annual_rates, first, last):
    calendar = pd.DatetimeIndex(calendar)
    if not calendar.is_monotonic_increasing or not calendar.is_unique:
        raise ValueError('Global financial calendar must be sorted/unique')
    lo, hi = calendar.searchsorted(first), calendar.searchsorted(last, side='right')
    span = calendar[lo:hi]
    if not len(span) or span[0] != first or span[-1] != last:
        raise ValueError('Global calendar must contain entry and exit dates')
    indices = np.arange(lo, hi)
    gaps = np.ones(len(span), dtype=float)
    mask = indices > 0
    gaps[mask] = ((calendar[indices[mask]]-calendar[indices[mask]-1])/pd.Timedelta(days=1)).to_numpy()
    rates = annual_rates.reindex(span).to_numpy(dtype=float)
    if not np.isfinite(rates).all():
        raise ValueError('Annual nominal rate does not cover teacher day')
    return span, gaps, rates, (rates/365.)*gaps


def fold(values):
    result = 0.
    for value in values:
        result += float(value)
    return result


def unit_values(raw, global_calendar, annual_rates, entry, exit, *, campaign_id=None):
    local, position, start, end, first, last = local_window(raw, int(entry), int(exit))
    daily = daily_unit(local, position)
    span, gaps, rates, rf = calendar_cost(global_calendar, annual_rates, first, last)
    own = span.isin(daily.index)
    daily = daily.reindex(span).fillna(0.)
    daily['calendar_gap'], daily['annual_rate'], daily['rf_unit'] = gaps, rates, rf
    daily['rf_cost'] = daily.eksp.to_numpy()*rf
    daily['excess'] = daily.net.to_numpy()-daily.rf_cost.to_numpy()
    daily['own_day'] = own
    daily.index.name = 'den'
    days = daily.reset_index()
    nominal, opportunity_cost, excess = fold(days.net), fold(days.rf_cost), fold(days.excess)
    ledger = pd.DataFrame([dict(bar=int(entry), timestamp=raw.vremya.iloc[entry],
        old_x=0., x=1., delta_x=1., fee=.0005, reason='paper_entry'),
        dict(bar=int(exit), timestamp=raw.vremya.iloc[exit], old_x=1., x=0.,
             delta_x=-1., fee=.0005, reason='paper_exit')])
    return dict(campaign_id=campaign_id, namespace='counterfactual_unit_excess',
        y_exc=excess, nominal=nominal, N=nominal, D=fold(days.eksp.to_numpy()*gaps), rf_cost=opportunity_cost, ticks=target_ticks([excess])[0],
        entry_bar=int(entry), exit_bar=int(exit), label_end=last+pd.Timedelta(days=1),
        window_start=start, window_end=end, days=days, ledger=ledger)


def paired_values(raw, global_calendar, annual_rates, entry, keep_exit, exit_exit,
                  *, parent=None, campaign_id=None):
    """Same original investment; reuse identical past and rebuild only EXIT day."""
    entry, keep_exit, exit_exit = int(entry), int(keep_exit), int(exit_exit)
    if not entry < exit_exit <= keep_exit < len(raw):
        raise ValueError('Paired EXIT must follow original entry and not KEEP')
    parent = unit_values(raw, global_calendar, annual_rates, entry, keep_exit,
                         campaign_id=campaign_id) if parent is None else parent
    if parent['entry_bar'] != entry or parent['exit_bar'] != keep_exit:
        raise ValueError('Paired parent/original trajectory mismatch')
    dates = pd.to_datetime(raw.vremya).dt.normalize()
    exit_day = dates.iloc[exit_exit]
    lo = max(0, int(dates.searchsorted(exit_day))-1)
    hi = int(dates.searchsorted(exit_day+pd.Timedelta(days=1)))
    local = raw.iloc[lo:hi].copy().reset_index(drop=True)
    local['den'] = pd.to_datetime(local.vremya).dt.normalize()
    indices = np.arange(lo, hi)
    position = ((indices >= entry) & (indices < exit_exit)).astype(float)
    exit_book = daily_unit(local, position)
    days = parent['days'].copy()
    current = days.den == exit_day
    future = days.den > exit_day
    financial = list(exit_book.columns)
    for column in financial:
        if column in days:
            days.loc[current, column] = float(exit_book.loc[exit_day, column])
            days.loc[future, column] = 0.
    days['rf_cost'] = days.eksp.to_numpy()*days.rf_unit.to_numpy()
    days['excess'] = days.net.to_numpy()-days.rf_cost.to_numpy()
    exit_y = fold(days.excess)
    paired = float(np.float64(parent['y_exc'])-np.float64(exit_y))
    return dict(campaign_id=campaign_id, namespace='paired_same_entry_keep_exit',
        entry_bar=entry, keep_exit_bar=keep_exit, exit_bar=exit_exit,
        y_keep=parent['y_exc'], y_exit=exit_y, y_cont=paired,
        ticks=target_ticks([paired])[0], label_end=parent['label_end'],
        N=fold(days.net), D=fold(days.eksp.to_numpy()*days.calendar_gap.to_numpy()),
        rf_cost=fold(days.rf_cost), days=days,
        exit_day_rows=days.loc[current].copy(), window_start=lo, window_end=hi)

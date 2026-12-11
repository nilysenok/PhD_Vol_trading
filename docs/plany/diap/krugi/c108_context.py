"""Pure prepared arrays and sparse noon pool; pinned inherited past levels."""
import numpy as np
import pandas as pd
from c103_inputs import normalize, standard_days
from c108_features import prepare, noon_features, snapshot as feature_snapshot


def previous_levels(bars, day_index):
    standard = standard_days(bars)
    standard['R1'], standard['R2'] = 2*standard.P-standard.low, standard.P+standard.high-standard.low
    previous = standard.index.searchsorted(day_index, side='left')-1
    fields = dict(P='P', S1='S1', S2='S2', R1='R1', R2='R2', A='atr20', Q0='vol20')
    values = {key: standard[source].to_numpy(float) for key, source in fields.items()}
    return {day.value: {key: float(value[j]) if j >= 0 else np.nan for key, value in values.items()}
            for day, j in zip(day_index, previous)}


def prepare_market(frames, calendar=None):
    bars = {ticker: normalize(raw) for ticker, raw in sorted(frames.items())}
    features = prepare(bars)
    if calendar is None:
        calendar = pd.DatetimeIndex(np.unique(np.concatenate([raw.den.to_numpy() for raw in bars.values()])))
    calendar = pd.DatetimeIndex(calendar)
    levels = {ticker: previous_levels(raw, calendar) for ticker, raw in bars.items()}
    return dict(bars=bars, features=features, calendar=calendar, levels=levels, pools={})


def clock_table(context, relative=False):
    if relative in context['pools']:
        return context['pools'][relative]
    rows = []
    for day in context['calendar']:
        if day.weekday() >= 5:
            continue
        levels = {ticker: mapping[day.value] for ticker, mapping in context['levels'].items()}
        snapshot = noon_features(context['bars'], levels, day, relative, context=context['features'])
        for ticker, row in snapshot.items():
            fields = dict(ticker=ticker, day=day, signal_time=row['signal_time'],
                signal_bar=row['signal_bar'], ready=row['ready'], reason=row['reason'],
                primitive_ready=row['primitive_ready'], joint_ready=row['joint_ready'],
                peer_ids=row['peer_ids'], peer_details=row.get('peer_details', []))
            fields.update(levels[ticker])
            fields.update(C=row.get('C', np.nan), W=row.get('W', np.nan))
            for index in range(8):
                fields[f'x{index}'] = row['features'][index] if row['ready'] else np.nan
                fields[f'b{index}'] = row['bins'][index] if row['ready'] else -1
            rows.append(fields)
    table = pd.DataFrame(rows)
    context['pools'][relative] = table
    return table


def snapshot(context, clock):
    clock = pd.Timestamp(clock)
    cache = context.setdefault('snapshots', {})
    if clock.value not in cache:
        day = clock.normalize().value
        levels = {ticker: values[day] for ticker, values in context['levels'].items()}
        cache[clock.value] = feature_snapshot(context['bars'], levels, clock,
                                             context=context['features'])
        # Full source bars + X/peer IDs are saved; do not retain17x16 nested
        # copies of the same primitive dictionaries for each virtual clock.
        for row in cache[clock.value].values():
            row.pop('peer_details', None)
    return cache[clock.value]


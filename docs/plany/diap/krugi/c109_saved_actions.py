"""Audit saved binary transitions/admission/frozen exits without execute/E."""
import numpy as np
import pandas as pd
from c109_models import integer
from c109_saved_teacher import observed_arrays, expected_exit


def decision_reason(item, position, blocked, clock):
    row, bundle = item['row'], item['bundle']
    if not row.ready:
        return 'undefined_features'
    if bundle is None or not bundle['valid']:
        return 'no_fit' if bundle is None else bundle['reason']
    if not item['passed']:
        return 'forecast_gate'
    return ('guard' if not row.eligible else 'occupied' if position > 0 else
            'blocked' if blocked else 'warmup' if clock.year < 2015 else 'entry_intent')


def close_decisions(tables, forecasts, frames):
    decisions = tables['decisions']
    closed = decisions[decisions.phase == 'close']
    lookup = {(row.ticker, integer(row.bar)): row for row in closed.itertuples(index=False)}
    if len(lookup) != len(closed):
        raise ValueError('Duplicate closed-clock decision evidence')
    exits = {}
    for ticker, raw in frames.items():
        x = raw.position.to_numpy(float)
        changed = np.flatnonzero((x == 0)&(np.r_[0., x[:-1]] > 0))
        exits[ticker] = pd.DatetimeIndex(raw.vremya.iloc[changed])
    seen, intents = set(), {}
    for (clock, ticker), item in forecasts.items():
        row, raw = item['row'], frames[ticker]
        if pd.isna(row.signal_bar):
            continue
        bar = integer(row.signal_bar)
        if not 0 <= bar < len(raw) or pd.Timestamp(raw.vremya.iloc[bar])+pd.Timedelta(minutes=10) != clock:
            raise ValueError('Decision raw bar escaped its observed close clock')
        past = exits[ticker].searchsorted(clock, side='left')
        blocked = past > 0 and exits[ticker][past-1].normalize() == clock.normalize()
        reason = decision_reason(item, float(raw.position.iloc[bar]), blocked, clock)
        key = (ticker, bar)
        if key not in lookup or lookup[key].action != reason or pd.Timestamp(lookup[key].clock) != clock:
            raise ValueError('Closed-clock action disagrees with saved phase/score/position')
        recorded, bundle = lookup[key], item['bundle']
        if bundle is not None and (recorded.model_id != bundle['model_id'] or
                                  pd.Timestamp(recorded.fit_cutoff) != bundle['fit_cutoff']):
            raise ValueError('Decision refers to a different phase snapshot')
        seen.add(key)
        if reason == 'entry_intent':
            intents[key] = item
    if seen != set(lookup):
        raise ValueError('Orphan decision not tied to a fixed own clock')
    return intents


def expected_fills(intents, frames):
    fills, rejected = {}, {}
    for (ticker, signal), item in intents.items():
        raw, row = frames[ticker], item['row']
        bar = signal+1
        if bar >= len(raw):
            continue
        stamp = pd.Timestamp(raw.vremya.iloc[bar])
        if stamp < pd.Timestamp(row.signal_time):
            raise ValueError('Pending entry precedes decision availability')
        allowed = (stamp.normalize() == pd.Timestamp(row.day).normalize() and stamp.hour < 18
            and stamp.year >= 2015 and stamp.weekday() < 5
            and ('zapret_div' not in raw or not bool(raw.zapret_div.iloc[bar])))
        (fills if allowed else rejected)[(ticker, bar)] = (signal, item)
    return fills, rejected


def transition_inventory(tables, frames):
    ledger = tables['ledger']
    mapping = ledger.groupby('ticker', sort=False).indices if len(ledger) else {}
    if not set(mapping).issubset(frames):
        raise ValueError('Orphan ticker in actual fill inventory')
    for ticker, raw in frames.items():
        x = raw.position.to_numpy(float)
        old = np.r_[0., x[:-1]]
        changed = np.flatnonzero(x != old)
        stored = ledger.iloc[mapping.get(ticker, np.array([], dtype=int))].sort_values('bar')
        if (not np.array_equal(stored.bar.to_numpy(), changed)
                or not np.array_equal(stored.x.to_numpy(float), x[changed])
                or not np.array_equal(stored.old_x.to_numpy(float), old[changed])
                or not np.array_equal(stored.fee.to_numpy(float), .0005*np.abs(x[changed]-old[changed]))):
            raise ValueError('Fill inventory/sizes/fees differ from actual position changes')
        if not pd.to_datetime(stored.timestamp).reset_index(drop=True).equals(pd.to_datetime(raw.vremya.iloc[changed]).reset_index(drop=True)):
            raise ValueError('Fill timestamp differs from observed own open')


def campaign_rows(tables, frames, fills):
    campaigns, seen = tables['campaigns'], set()
    mapping = campaigns.groupby('ticker', sort=False).indices if len(campaigns) else {}
    if not set(mapping).issubset(frames):
        raise ValueError('Orphan ticker in campaign inventory')
    for ticker, raw in frames.items():
        array = observed_arrays(raw)
        x, previous_exit = raw.position.to_numpy(float), None
        entries = np.flatnonzero((x > 0)&(np.r_[0., x[:-1]] == 0))
        actual_exits = np.flatnonzero((x == 0)&(np.r_[0., x[:-1]] > 0))
        stored = campaigns.iloc[mapping.get(ticker, np.array([], dtype=int))].sort_values('entry_bar')
        if not np.array_equal(stored.entry_bar.to_numpy(), entries):
            raise ValueError('Campaign inventory differs from actual series entries')
        for number, row in enumerate(stored.itertuples(index=False), 1):
            entry = integer(row.entry_bar)
            key = (ticker, entry)
            if key not in fills or integer(row.campaign) != number:
                raise ValueError('Campaign has no permitted fixed-clock admission')
            signal, item = fills[key]
            own, bundle = item['row'], item['bundle']
            stamp = pd.Timestamp(raw.vremya.iloc[entry])
            if previous_exit is not None and stamp.normalize() <= previous_exit.normalize():
                raise ValueError('Actual series re-entered on its full-exit date')
            if (integer(row.signal_bar) != signal or pd.Timestamp(row.signal_time) != pd.Timestamp(own.signal_time)
                    or pd.Timestamp(row.entry) != stamp or row.model_id != bundle['model_id']
                    or row.fit_id != bundle['fit_id'] or pd.Timestamp(row.fit_cutoff) != bundle['fit_cutoff']
                    or row.lower != own.lower or row.target != own.target or row.deadline_days != own.deadline_days):
                raise ValueError('Entry snapshot/price barriers were replaced after signal')
            deadline = min(stamp.normalize()+pd.offsets.BDay(int(own.deadline_days))+pd.Timedelta(hours=18),
                           stamp.normalize()+pd.offsets.BDay(6)+pd.Timedelta(hours=10))
            if pd.Timestamp(row.cap) != deadline:
                raise ValueError('Active campaign calendar deadline was changed')
            exit_ = expected_exit(array, entry, float(own.lower), float(own.target), int(own.deadline_days))
            later = actual_exits.searchsorted(entry, side='right')
            if (None if later == len(actual_exits) else int(actual_exits[later])) != exit_:
                raise ValueError('Actual zero transition differs from the frozen first exit')
            if exit_ is None:
                if row.status != 'open' or pd.notna(row.exit_bar) or pd.notna(row.exit):
                    raise ValueError('Right-mark campaign invented an observed exit')
            else:
                previous_exit = pd.Timestamp(raw.vremya.iloc[exit_])
                if row.status != 'closed' or integer(row.exit_bar) != exit_ or pd.Timestamp(row.exit) != previous_exit:
                    raise ValueError('Actual exit violates immutable price/cap rule')
                if exit_ >= len(x) or x[exit_] != 0:
                    raise ValueError('Declared exit did not close the actual position')
            seen.add(key)
    if seen != set(fills):
        raise ValueError('Permitted next-open entry omitted from actual campaign evidence')


def rejected_rows(tables, rejected):
    rows = tables['decisions'][tables['decisions'].phase == 'open']
    seen = set()
    for row in rows.itertuples(index=False):
        key = (row.ticker, integer(row.bar))
        if key not in rejected or key in seen or row.action != 'entry_rejected':
            raise ValueError('Unexpected open rejection or hidden retry')
        signal, item = rejected[key]
        if integer(row.signal_bar) != signal or row.model_id != item['bundle']['model_id']:
            raise ValueError('Rejected pending entry changed its original snapshot')
        seen.add(key)
    if seen != set(rejected):
        raise ValueError('Cancelled next-open pending entry lacks its rejection trace')


def verify_actions(tables, forecasts):
    if not tables['decisions'].phase.isin(('open', 'close')).all():
        raise ValueError('Unknown actual decision phase')
    frames = {ticker: part.sort_values('bar').reset_index(drop=True)
              for ticker, part in tables['positions'].groupby('ticker', sort=False)}
    transition_inventory(tables, frames)
    intents = close_decisions(tables, forecasts, frames)
    fills, rejected = expected_fills(intents, frames)
    campaign_rows(tables, frames, fills)
    rejected_rows(tables, rejected)
    verify_dense_states(tables, frames, intents)


def verify_dense_states(tables, frames, intents):
    state_groups = tables['states'].groupby('ticker', sort=False).indices
    campaigns = tables['campaigns']
    campaign_groups = campaigns.groupby('ticker', sort=False).indices if len(campaigns) else {}
    if set(state_groups) != set(frames):
        raise ValueError('Decision-state ticker coverage incomplete')
    for ticker, raw in frames.items():
        state = tables['states'].iloc[state_groups[ticker]].sort_values('bar')
        if not np.array_equal(state.bar.to_numpy(), np.arange(len(raw))):
            raise ValueError('Decision-state raw bar coverage incomplete')
        if (not np.array_equal(state.position.to_numpy(), raw.position.to_numpy())
                or not np.array_equal(pd.to_datetime(state.closedtimestamp).to_numpy(),
                    pd.to_datetime(raw.vremya).to_numpy()+np.timedelta64(10, 'm'))):
            raise ValueError('Decision-state positions/availability differ from raw money arrays')
        owners, pending = np.zeros(len(raw), np.int64), np.zeros(len(raw), np.int8)
        subset = campaigns.iloc[campaign_groups.get(ticker, np.array([], dtype=int))]
        for row in subset.itertuples(index=False):
            entry = integer(row.entry_bar)
            end = len(raw) if pd.isna(row.exit_bar) else integer(row.exit_bar)
            owners[entry:end] = integer(row.campaign)
            price, volume = raw.close.iloc[entry:end].to_numpy(float), raw.volume.iloc[entry:end].to_numpy()
            hit = (volume > 0)&((price <= row.lower)|(price >= row.target))
            pending[entry:end][hit] = -1
        for (own_ticker, bar) in intents:
            if own_ticker == ticker:
                pending[bar] = 1
        if not np.array_equal(state.campaign.to_numpy(), owners) or not np.array_equal(state.pending.to_numpy(), pending):
            raise ValueError('Decision-state campaign ownership/pending directive differs')

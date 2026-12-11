"""Saved decisions/intents/fills/unit-state audit, never calls an executor."""
import numbers
import numpy as np
import pandas as pd
from c110_persistence import exact_string
from c110_spec import deadline


def same(a, b, label):
    if pd.isna(a) and pd.isna(b):
        return
    if a != b:
        raise ValueError('Saved trace mismatch: '+label)


def exact_score(snapshot, event):
    if snapshot['status'] == 'COLD_TRAIN':
        return dict(mode='COLD_B0', admitted=True, FY=None, FU=None, numerator=None, denominator=None)
    model = snapshot['model']
    if snapshot['name'].endswith('-1'):
        values = {}
        for key in ('Y', 'U'):
            head = model[key]
            value = head['f0']
            for tree in head['trees']:
                node = tree
                while 'leaf' not in node:
                    node = node['left'] if event[f'b{node["feature"]}'] <= node['boundary'] else node['right']
                value += node['leaf']
            values[key] = value
        return dict(mode='VALID_PAIR', admitted=values['Y'] > 150000 and values['U'] > 0,
                    FY=values['Y'], FU=values['U'], numerator=None, denominator=None)
    cell = 2*int(event['x1'] >= 4)+int(event['x0'] >= .5)
    value = model['paper_cells'].get(str(event['ticker']), model['cells'])[cell]
    n, d = value['numerator'], value['denominator']
    return dict(mode='VALID_SHRINK', admitted=n > 150000*d,
                FY=None, FU=None, numerator=n, denominator=d)


def ledger_position_link(raw, ledger, trace):
    x = raw.position.to_numpy(float)
    if not np.isfinite(x).all() or not np.isin(x, [0., 1.]).all():
        raise ValueError('New candidate units must be finite exactly0/1')
    if (x[pd.to_datetime(raw.vremya).dt.year.to_numpy() < 2015] != 0).any():
        raise ValueError('New candidate actual2014 must be flat')
    if trace.bar.tolist() != list(range(len(raw))) or not np.array_equal(trace.position.to_numpy(float), x):
        raise ValueError('Saved full position trace coverage/units differ')
    if pd.to_datetime(trace.timestamp).tolist() != pd.to_datetime(raw.vremya).tolist():
        raise ValueError('Saved full trace timestamps differ')
    old = np.r_[0., x[:-1]]
    changed = np.flatnonzero(x != old)
    if ledger.bar.tolist() != changed.tolist():
        raise ValueError('Saved actual fills incomplete or duplicated')
    for row, bar in zip(ledger.to_dict('records'), changed):
        for key, value in (('old_x', old[bar]), ('x', x[bar]), ('delta_x', x[bar]-old[bar]),
                           ('fee', .0005*abs(x[bar]-old[bar])), ('price', float(raw.open.iloc[bar]))):
            same(row[key], value, key)
        same(pd.Timestamp(row['timestamp']), pd.Timestamp(raw.vremya.iloc[bar]), 'fill time')
    return x


def decision_link(events, decisions, raw, ledger, snapshots, name):
    source = decisions.loc[decisions.action == 'source'].set_index('source_id', drop=False)
    if source.index.duplicated().any() or list(source.index) != events.source_id.tolist():
        raise ValueError('Missing/duplicated source decision IDs')
    exits = ledger.loc[ledger.x == 0]
    exit_bars = exits.bar.to_numpy(dtype=np.int64)
    entry_map = {key: part.bar.tolist() for key, part in ledger.loc[ledger.x == 1].groupby('source_id')}
    for event in events.to_dict('records'):
        row = source.loc[event['source_id']]
        bar, day = int(event['bar']), pd.Timestamp(event['signal_date'])
        eligible = bool(event['admission_ready']) and day.year >= 2015
        prior_exit = int(exit_bars.searchsorted(bar, side='right'))-1
        blocked = bool(prior_exit >= 0 and pd.Timestamp(exits.timestamp.iloc[prior_exit]).normalize() == day)
        eligible &= raw.position.iloc[bar] == 0 and not blocked
        score, snapshot = None, None
        if eligible:
            if name.endswith('-3'):
                score = dict(mode='DETERMINISTIC', admitted=True, FY=None, FU=None, numerator=None, denominator=None)
            else:
                if day.year not in snapshots:
                    raise ValueError('Missing actual current-year effective model snapshot')
                snapshot = snapshots[day.year]
                score = exact_score(snapshot, event)
            eligible = score['admitted']
        same(bool(row.selected), bool(eligible), 'source selection')
        same(row['mode'], None if score is None else score['mode'], 'effective decision mode')
        same(row.model_id, None if snapshot is None else snapshot['model_id'], 'decision snapshot')
        same(pd.Timestamp(row.decision_time), pd.Timestamp(event['signal_time']), 'decision availability')
        for key in ('FY', 'FU', 'numerator', 'denominator'):
            expected = None if score is None else score[key]
            if expected is None:
                if not pd.isna(row[key]):
                    raise ValueError('Unexpected saved exact score')
            elif exact_string(row[key]) != expected:
                raise ValueError('Saved exact score differs from immutable model')
        selected_fills(event, eligible, raw, entry_map)


def selected_fills(event, selected, raw, entry_map):
    expected = None
    entry = int(event['bar'])+1
    if selected and entry < len(raw):
        time = pd.Timestamp(raw.vremya.iloc[entry])
        same_day = time.normalize() == pd.Timestamp(event['signal_date'])
        ban = bool(raw.zapret_div.iloc[entry]) if 'zapret_div' in raw else False
        if same_day and time < time.normalize()+pd.Timedelta(hours=18) and not ban:
            expected = entry
    if entry_map.get(event['source_id'], []) != ([] if expected is None else [expected]):
        raise ValueError('Saved selected pending entry/fill completeness differs')


def campaign_link(campaigns, modes, ledger, raw, name, events, decisions):
    entries = ledger.loc[ledger.x == 1]
    if campaigns.source_id.tolist() != entries.source_id.tolist() or modes.source_id.tolist() != entries.source_id.tolist():
        raise ValueError('Saved campaign/mode entry coverage differs')
    source_index = {key: part for key, part in ledger.groupby('source_id', sort=False)}
    event_index = events.set_index('source_id')
    decision_index = decisions.loc[decisions.action == 'source'].set_index('source_id')
    mode_index = modes.set_index('source_id')
    for ordinal, campaign in enumerate(campaigns.to_dict('records'), 1):
        fills = source_index[campaign['source_id']]
        event = event_index.loc[campaign['source_id']]
        decision = decision_index.loc[campaign['source_id']]
        mode = mode_index.loc[campaign['source_id']]
        for key in ('L_star', 'Q0', 'A14', 'Vbar20', 'signal_start', 'signal_time', 'signal_date', 'bar'):
            same(campaign[key], event[key], 'entry-frozen '+key)
        for key in ('mode', 'model_id'):
            same(campaign[key], decision[key], 'campaign '+key)
            same(mode[key], decision[key], 'entry-mode '+key)
            for value in fills[key]:
                same(value, campaign[key], 'fill-frozen '+key)
        same(campaign['model_cutoff'], decision['cutoff'], 'entry-frozen cutoff')
        same(campaign['campaign'], ordinal, 'campaign ordinal')
        if fills.campaign.tolist() != [ordinal]*len(fills):
            raise ValueError('Fill campaign IDs differ')
        entry = int(fills.iloc[0].bar)
        cap = deadline(raw.vremya.iloc[entry], name[:2], 3 if name.endswith('-3') else 0)
        same(campaign['cap'], cap, 'frozen cap')
        same(campaign['entry_bar'], entry, 'campaign entry membership')
        same(mode['entry_bar'], entry, 'entry-mode executed membership')
        same(mode['timestamp'], fills.iloc[0].timestamp, 'entry-mode executed timestamp')
        same(mode['cap'], campaign['cap'], 'entry-mode frozen cap')
        same(mode['cutoff'], decision['cutoff'], 'entry-mode frozen cutoff')
        cap_index = int(pd.DatetimeIndex(raw.vremya).searchsorted(cap))
        if cap_index < len(raw) and (len(fills) != 2 or int(fills.iloc[1].bar) > cap_index):
            raise ValueError('Mandatory known calendar cap not executed')
        if not name.endswith('-3') and cap_index < len(raw):
            if int(fills.iloc[1].bar) != cap_index or fills.iloc[1].reason != 'cap':
                raise ValueError('B0 holding changed by undeclared exit')
        if len(fills) == 1:
            if campaign['status'] != 'open' or not pd.isna(campaign['exit_bar']):
                raise ValueError('Right-mark campaign cannot be closed')
        elif len(fills) == 2:
            if campaign['status'] != 'closed' or campaign['exit_bar'] != fills.iloc[1].bar:
                raise ValueError('Saved campaign observed exit differs')
        else:
            raise ValueError('Unit candidate must have one entry and at most one full exit')


def verify_trace(tables, metadata, raw_by_ticker, snapshots, name):
    required = {'trace_positions', 'ledger', 'executions', 'decisions', 'campaigns', 'modes', 'clock', 'instructions'}
    if not required.issubset(tables):
        raise ValueError('Missing complete actual trace tables')
    for key in required:
        if not set(tables[key].ticker).issubset(raw_by_ticker):
            raise ValueError('Unknown ticker in saved actual trace: '+key)
    pd.testing.assert_frame_equal(tables['ledger'], tables['executions'], check_dtype=False, check_exact=True)
    mode_counts = tables['modes']['mode'].value_counts().to_dict()
    if metadata['modes'] != mode_counts:
        raise ValueError('Saved actual mode counts differ')
    trace_groups = tables['trace_positions'].groupby('ticker', sort=False).indices
    if set(trace_groups) != set(raw_by_ticker):
        raise ValueError('Missing full ticker position traces')
    for ticker, raw in raw_by_ticker.items():
        subset = lambda key: tables[key].loc[tables[key].ticker == ticker].reset_index(drop=True)
        ledger, decisions = subset('ledger'), subset('decisions')
        trace = tables['trace_positions'].iloc[trace_groups[ticker]].reset_index(drop=True)
        ledger_position_link(raw, ledger, trace)
        events = subset('events')
        decision_link(events, decisions, raw, ledger, snapshots, name)
        campaign_link(subset('campaigns'), subset('modes'), ledger, raw, name, events, decisions)
        from c110_saved_clock import verify_clocks, verify_instructions
        verify_clocks(subset('clock'), subset('campaigns'), raw, ledger, name)
        verify_instructions(subset('instructions'), decisions, subset('clock'))
    return True

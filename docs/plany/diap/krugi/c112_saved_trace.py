"""Saved C112 witnesses and ledger audit. Never calls source/executor/ETL."""
import numbers
import numpy as np
import pandas as pd
from c110_saved_trace import ledger_position_link, same
from c112_spec import specification, deadline, window


def used_bar(raw, bar, source_id):
    row = raw.iloc[bar]
    values = [float(row[k]) for k in ('open', 'high', 'low', 'close', 'volume')]
    o, h, low, c, volume = values
    if (not np.isfinite(values).all() or min(values[:4]) <= 0 or volume < 0
            or h < max(o, c) or low > min(o, c) or h < low):
        raise ValueError(f'Saved DOMAIN_ERROR source_id={source_id} bar={bar} time={row.vremya}')
    return o, h, low, c, volume


def expected_acceptance(raw, event, op):
    bar = int(event['bar'])
    o, h, low, c, _ = used_bar(raw, bar, event['source_id'])
    if op['mechanism'] == 1:
        yes = (c-o > 0 or op['variant'] == 'CLV_ONLY') and ((c-low)-(h-c) > 0 or op['variant'] == 'BODY_ONLY')
        return (bar if yes else None), [('shape', bar, bool(yes))]
    if op['mechanism'] == 2 and op['k'] == 0:
        return bar, []
    witnesses, count, touched = [], 0, op['r'] == 0
    for j in range(bar+1, len(raw)):
        start = pd.Timestamp(raw.vremya.iloc[j])
        if start.normalize() != pd.Timestamp(event['signal_date']) or not window(start, op['strategy']):
            return None, witnesses+[('cancel', j, False)]
        if start+pd.Timedelta(minutes=10) >= start.normalize()+pd.Timedelta(hours=18):
            return None, witnesses+[('cancel', j, False)]
        _, _, low, close, volume = used_bar(raw, j, event['source_id'])
        if op['mechanism'] == 2:
            yes = bool(volume > 0 and low >= event['L_star'])
            witnesses.append(('fullbar', j, yes))
            if not yes:
                return None, witnesses
            count += 1
            if count == op['k']:
                return j, witnesses
        elif volume == 0:
            witnesses.append(('retest', j, False))
        elif touched:
            yes = bool(close > event['L_star'])
            witnesses.append(('reclaim', j, yes))
            if yes:
                return j, witnesses
        else:
            yes = bool(close <= event['L_star'])
            witnesses.append(('retest', j, yes))
            count = count+1 if yes else 0
            touched = count >= op['r']
    return None, witnesses


def source_links(tables, raw, ticker, op):
    sub = lambda key: tables[key].loc[tables[key].ticker == ticker].reset_index(drop=True)
    events, freezes, decisions = sub('events'), sub('source_freeze'), sub('decisions')
    ledger, instructions = sub('ledger'), sub('instructions')
    if freezes.source_id.tolist() != events.source_id.tolist():
        raise ValueError('C112 missing/duplicated frozen physical source')
    sources = decisions.loc[decisions.action == 'source']
    if sources.source_id.tolist() != events.source_id.tolist():
        raise ValueError('C112 source decisions missing/duplicated')
    for key in ('source_ready', 'quota_burned', 'common_ready', 'admission_ready'):
        if not freezes[key].equals(events[key].astype('boolean')):
            raise ValueError('C112 frozen native/common flags changed')
    exits = ledger.loc[ledger.x == 0]
    exit_times = pd.DatetimeIndex(exits.timestamp)
    intended = []
    for event, frozen, source in zip(events.to_dict('records'), freezes.to_dict('records'), sources.to_dict('records')):
        bar, day = int(event['bar']), pd.Timestamp(event['signal_date'])
        values = used_bar(raw, bar, event['source_id'])
        for key, value in zip(('source_open', 'source_high', 'source_low', 'source_close', 'source_volume'), values):
            same(frozen[key], value, key)
        blocked = exit_times[exit_times <= pd.Timestamp(event['signal_time'])].normalize()
        free = bool(raw.position.iloc[bar] == 0 and not (len(blocked) and blocked.max() >= day))
        eligible = bool(event['admission_ready']) and free and day.year >= 2015
        if not frozen['domain_checked'] or bool(frozen['actual_free']) != free or bool(source['predicate']) != eligible:
            raise ValueError('C112 used-source domain/actual-free guards differ')
        for key in ('L_star', 'A14', 'Vbar20', 'A20', 'Q0', 'signal_start', 'signal_time', 'signal_date'):
            same(frozen[key], event[key], 'source frozen '+key)
        acceptance, witnesses = expected_acceptance(raw, event, op) if eligible else (None, [])
        saved = decisions.loc[(decisions.source_id == event['source_id'])&~decisions.action.isin(['source'])]
        saved = saved.loc[~((saved.action == 'cancel')&(saved.reason == 'fill_guard'))]
        observed = [(r.action, int(r.bar), bool(r.predicate)) for r in saved.itertuples()]
        if observed != witnesses:
            raise ValueError('C112 full acceptance/cancel/reject witness inventory differs')
        witness_values(saved, raw, event)
        if acceptance is not None:
            intended.append((event['source_id'], acceptance))
    if list(zip(instructions.source_id, instructions.acceptance_bar)) != intended:
        raise ValueError('C112 intent inventory or acceptance clock differs')
    return sub, intended


def witness_values(saved, raw, event):
    for row in saved.to_dict('records'):
        bar = int(row['bar'])
        start = pd.Timestamp(raw.vremya.iloc[bar])
        stamp = start if row['phase'] == 'open' else start+pd.Timedelta(minutes=10)
        same(pd.Timestamp(row['decision_time']), stamp, 'decision close/open availability')
        same(row['L_star'], event['L_star'], 'immutable decision level')
        if row['action'] == 'cancel':
            continue
        o, high, low, close, _ = used_bar(raw, bar, event['source_id'])
        same(row['observed_close'], close, 'closed witness price')
        if row['action'] in ('shape', 'fullbar'):
            same(row['observed_low'], low, 'closed witness low')
        if row['action'] == 'shape':
            same(row['B'], close-o, 'body arithmetic')
            same(row['D'], (close-low)-(high-close), 'CLV numerator arithmetic')


def instruction_fills(raw, instructions, ledger, campaigns, modes, op):
    expected = []
    for row in instructions.to_dict('records'):
        bar = int(row['acceptance_bar'])
        if pd.Timestamp(row['decision_time']) != pd.Timestamp(raw.vremya.iloc[bar])+pd.Timedelta(minutes=10):
            raise ValueError('C112 acceptance must close before pending')
        j = bar+1
        if j >= len(raw):
            continue
        stamp = pd.Timestamp(raw.vremya.iloc[j])
        if (stamp.normalize() == pd.Timestamp(row['source_time']).normalize()
                and stamp < stamp.normalize()+pd.Timedelta(hours=18) and not bool(raw.zapret_div.iloc[j])):
            expected.append((row['source_id'], j))
    entries = ledger.loc[ledger.x == 1]
    if list(zip(entries.source_id, entries.bar)) != expected:
        raise ValueError('C112 missing/extra/early/replacement actual fill')
    if campaigns.source_id.tolist() != entries.source_id.tolist() or modes.source_id.tolist() != entries.source_id.tolist():
        raise ValueError('C112 actual campaign/mode coverage differs')
    for ordinal, campaign in enumerate(campaigns.to_dict('records'), 1):
        fills = ledger.loc[ledger.source_id == campaign['source_id']]
        entry = int(campaign['entry_bar'])
        cap = deadline(raw.vremya.iloc[entry], op['strategy'])
        stop = int(pd.DatetimeIndex(raw.vremya).searchsorted(cap))
        wanted = [entry]+([stop] if stop < len(raw) else [])
        if fills.bar.tolist() != wanted or fills.campaign.tolist() != [ordinal]*len(wanted):
            raise ValueError('C112 B0 holding/cap priority/actual campaign differs')
        for row in fills.to_dict('records'):
            for key, value in (('mode', op['mode']), ('variant', op['variant']), ('policy_id', op['policy_id']), ('cap', cap)):
                same(row[key], value, 'frozen fill '+key)
            for key in ('source_bar', 'source_time', 'acceptance_bar', 'acceptance_time'):
                same(row[key], campaign[key], 'frozen execution '+key)
        for key in ('source_bar', 'source_time', 'acceptance_bar', 'acceptance_time', 'entry_bar', 'entry', 'cap'):
            same(modes.iloc[ordinal-1][key], campaign[key], 'entry mode '+key)
        same(campaign['entry'], raw.vremya.iloc[entry], 'actual entry')
        same(campaign['cap'], cap, 'campaign cap')
        if stop < len(raw):
            same(campaign['exit'], raw.vremya.iloc[stop], 'actual exit')
            same(campaign['exit_bar'], stop, 'observed cap exit')
            same(campaign['status'], 'closed', 'closed campaign')
        elif campaign['status'] != 'open' or pd.notna(campaign['exit_bar']):
            raise ValueError('C112 rightmark cannot be a closed campaign')


def verify_trace(tables, metadata, raw_by_ticker, name):
    op = specification(name, None if metadata.get('variant') == 'CENTRE' else metadata.get('variant'))
    if any(metadata.get(k) != op[k] for k in ('policy_id', 'mode', 'variant')):
        raise ValueError('C112 policy metadata inconsistent')
    if len(tables['model_states']) or list(tables['model_states']) != ['policy_id', 'year', 'cutoff', 'status', 'model_id', 'requests', 'trained', 'teacher_requests']:
        raise ValueError('C112 unexpected model body/state')
    if any(type(metadata.get(key)) is not int or metadata[key] != 0 for key in ('fit_requests', 'teacher_requests', 'trained_heads')):
        raise ValueError('C112 model/teacher manifest counters must be zero')
    for key in ('waiting', 'decisions', 'instructions', 'ledger', 'modes', 'campaigns', 'source_freeze',
                'trace_positions', 'executions'):
        part = tables[key]
        if part.ticker.isna().any() or not set(part.ticker).issubset(raw_by_ticker):
            raise ValueError('Foreign ticker in C112 trace')
        for field in ('policy_id', 'variant', 'mode'):
            if field in part and (part[field].isna().any() or not part[field].eq(op[field]).all()):
                raise ValueError('Foreign policy in C112 trace')
    if tables['decisions'].decision_id.duplicated().any():
        raise ValueError('C112 duplicated exact decision identity')
    for ticker, raw in raw_by_ticker.items():
        sub, intended = source_links(tables, raw, ticker, op)
        ledger, trace, waiting = sub('ledger'), sub('trace_positions'), sub('waiting')
        ledger_position_link(raw, ledger, trace)
        pd.testing.assert_frame_equal(ledger, sub('executions'), check_dtype=False, check_exact=True)
        if waiting.bar.tolist() != list(range(len(raw))) or not np.array_equal(waiting.position.to_numpy(float), raw.position.to_numpy(float)):
            raise ValueError('C112 dense close-phase waiting/position inventory differs')
        expected = pd.to_datetime(raw.vremya)+pd.Timedelta(minutes=10)
        if pd.to_datetime(waiting.decision_time).tolist() != expected.tolist():
            raise ValueError('C112 waiting observation is not closed-bar available')
        instruction_fills(raw, sub('instructions'), ledger, sub('campaigns'), sub('modes'), op)

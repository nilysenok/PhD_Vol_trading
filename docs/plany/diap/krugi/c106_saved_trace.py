"""Fail-closed saved evidence coverage/relations, never reconstructs a policy."""
import json
import math
import numpy as np
import pandas as pd
from c104_artifacts import within, canonical


def load_tables(root, artifacts, required):
    if not required.issubset(artifacts):
        raise ValueError('Missing required complete C106 evidence tables')
    return {key: pd.read_parquet(within(root, artifacts[key]['path'])) for key in required}


def aligned(reference, frame, label, position=False, unit=False):
    required = {'ticker', 'bar', 'timestamp'} | ({'position'} if position else set())
    if not required.issubset(frame):
        raise ValueError('Missing full-grid evidence schema: '+label)
    out = frame.sort_values(['ticker', 'bar']).reset_index(drop=True)
    if not reference[['ticker', 'bar']].equals(out[['ticker', 'bar']]):
        raise ValueError('Incomplete/duplicate evidence bar grid: '+label)
    if not pd.DatetimeIndex(reference.vremya).equals(pd.DatetimeIndex(out.timestamp)):
        raise ValueError('Evidence timestamps differ from raw grid: '+label)
    if position:
        values = out.position.to_numpy(float)
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError('Invalid saved position values: '+label)
        if unit and not np.isin(values, [0., 1.]).all():
            raise ValueError('Shadow positions/directives must be unit: '+label)
    return out


def same_positions(first, second, label):
    if not np.array_equal(first.position.to_numpy(), second.position.to_numpy()):
        raise ValueError('Saved position/directive mismatch: '+label)


def same_events(first, second):
    if set(first.columns) != set(second.columns):
        raise ValueError('Shadow/source event schemas differ')
    columns = sorted(first.columns)
    rows = lambda frame: sorted((canonical(x) for x in frame[columns].to_dict('records')))
    if rows(first) != rows(second):
        raise ValueError('Shadow events differ from immutable source events')
    if 'source_id' in first and first.source_id.duplicated().any():
        raise ValueError('Duplicate immutable source IDs')


def source_evidence(root, artifacts, reference):
    keys = {'events', 'shadow_events', 'shadow_positions', 'shadow_directives', 'directives'}
    tables = load_tables(root, artifacts, keys)
    shadow = aligned(reference, tables['shadow_positions'], 'shadow_positions', True, True)
    directives = aligned(reference, tables['shadow_directives'], 'shadow_directives', True, True)
    standalone = aligned(reference, tables['directives'], 'directives', True, True)
    same_positions(shadow, directives, 'shadow')
    same_positions(reference, standalone, 'standalone')
    same_events(tables['events'], tables['shadow_events'])


def saved_score_records(tables):
    records, seen = [], set()
    required = {'ticker', 'signal_time', 'entry_time', 'entry_price', 'exit_time', 'exit_price', 'fees'}
    for expert in (1, 2):
        frame = tables[f'expert{expert}_campaigns']
        if frame.empty:
            continue
        if not required.issubset(frame):
            raise ValueError('Closed-score campaign schema incomplete')
        for item in frame.to_dict('records'):
            if pd.isna(item['exit_time']):
                continue
            entry, exit_time = pd.Timestamp(item['entry_time']), pd.Timestamp(item['exit_time'])
            if pd.isna(entry) or exit_time <= entry:
                raise ValueError('Closed campaign has invalid entry/exit chronology')
            if entry.year < 2014:
                continue
            identifier = item.get('execution_id', item.get('campaign_id'))
            if identifier is None or pd.isna(identifier) or (expert, identifier) in seen:
                raise ValueError('Missing/duplicate saved closed campaign ID')
            seen.add((expert, identifier))
            records.append(dict(item, expert=expert, identifier=identifier,
                entry_time=entry, exit_time=exit_time, signal_time=pd.Timestamp(item['signal_time'])))
    return sorted(records, key=lambda x: (x['exit_time'], x['expert'], str(x['ticker']), x['signal_time']))


def saved_fill_groups(tables):
    groups = {}
    for expert in (1, 2):
        ledger = tables[f'expert{expert}_ledger']
        if ledger.empty:
            continue
        required = {'ticker', 'timestamp', 'old_x', 'x', 'fee', 'price'}
        identifiers = {'execution_id', 'campaign_id'} & set(ledger.columns)
        if not required.issubset(ledger) or not identifiers:
            raise ValueError('Saved shadow fill fee schema incomplete')
        for identifier in sorted(identifiers):
            for (ticker, value), frame in ledger.groupby(['ticker', identifier], sort=False):
                groups[(expert, identifier, str(ticker), value)] = frame
    return groups


def saved_campaign_score(record, groups):
    identifier = 'execution_id' if 'execution_id' in record else 'campaign_id'
    key = (record['expert'], identifier, str(record['ticker']), record[identifier])
    if key not in groups:
        raise ValueError('Available score lacks its actual shadow fill fees')
    fills = groups[key]
    if (len(fills) != 2 or fills.old_x.tolist() != [0., 1.] or fills.x.tolist() != [1., 0.]):
        raise ValueError('Closed unit campaign requires its complete actual two-fill journal')
    if (pd.Timestamp(fills.timestamp.iloc[0]) != record['entry_time']
            or pd.Timestamp(fills.timestamp.iloc[1]) != record['exit_time']
            or fills.price.iloc[0] != record['entry_price'] or fills.price.iloc[1] != record['exit_price']):
        raise ValueError('Closed score prices/times differ from actual shadow fills')
    fees = 0.
    for fill in fills.itertuples():
        expected = .0005*abs(float(fill.x)-float(fill.old_x))
        if not math.isfinite(float(fill.fee)) or fill.fee != expected:
            raise ValueError('Wrong saved shadow proportional execution fee')
        fees = float(fees+float(fill.fee))
    entry, exit_price = float(record['entry_price']), float(record['exit_price'])
    if (not all(math.isfinite(x) for x in (entry, exit_price, fees))
            or min(entry, exit_price) <= 0 or fees != record['fees']):
        raise ValueError('Available closed price/fee score evidence invalid')
    score = math.log(exit_price/entry)-fees
    if not math.isfinite(score) or ('score' in record and record['score'] != score):
        raise ValueError('Saved closed score disagrees with actual price/fill-fee formula')
    return score


def selected_ids(value):
    if isinstance(value, str):
        value = json.loads(value)
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, list):
        raise ValueError('Saved selected IDs must be a complete ordered list')
    return value


def closed_score_evidence(root, artifacts, tables):
    global_table = tables['global_alpha'].sort_values('day')
    required = {'day', 'G1', 'G2', 'n1', 'n2', 'selected1', 'selected2'}
    if not required.issubset(global_table):
        raise ValueError('Missing closed-score/count/selection evidence')
    records = saved_score_records(tables)
    fill_groups = saved_fill_groups(tables)
    totals, identifiers, pointer = {1: 0., 2: 0.}, {1: [], 2: []}, 0
    for row in global_table.itertuples():
        day = pd.Timestamp(row.day)
        while pointer < len(records) and records[pointer]['exit_time'] < day:
            record = records[pointer]
            expert = record['expert']
            totals[expert] = float(totals[expert]+saved_campaign_score(record, fill_groups))
            identifiers[expert].append(record['identifier'])
            pointer += 1
        for expert in (1, 2):
            if (getattr(row, 'G'+str(expert)) != totals[expert]/17.
                    or getattr(row, 'n'+str(expert)) != len(identifiers[expert])
                    or selected_ids(getattr(row, 'selected'+str(expert))) != identifiers[expert]):
                raise ValueError('Global G/count/selected IDs differ from available closed shadow labels')
    actual = tables['alpha']
    for key in ('G1', 'G2', 'n1', 'n2', 'selected1', 'selected2'):
        if key not in actual:
            raise ValueError('Per-paper alpha lacks complete closed-score evidence')
    lookup = global_table.set_index('day')
    for row in actual.itertuples():
        expected = lookup.loc[pd.Timestamp(row.day)]
        for key in ('G1', 'G2', 'n1', 'n2'):
            if getattr(row, key) != expected[key]:
                raise ValueError('Per-paper/global closed-score scalar mismatch')
        for key in ('selected1', 'selected2'):
            if selected_ids(getattr(row, key)) != selected_ids(expected[key]):
                raise ValueError('Per-paper/global selected campaign IDs mismatch')


def alpha_evidence(reference, masks, tables):
    columns = ['a0', 'a1', 'a2']
    global_table = tables['global_alpha'].copy()
    required = {'day', 'cutoff', 'G1', 'G2', *columns}
    if not required.issubset(global_table):
        raise ValueError('Missing global alpha schema')
    global_table['day'] = pd.to_datetime(global_table.day)
    dates = pd.DatetimeIndex(sorted(reference.den.unique()))
    if global_table.day.duplicated().any() or not pd.DatetimeIndex(sorted(global_table.day)).equals(dates):
        raise ValueError('Global alpha dates incomplete/duplicate')
    global_table = global_table.set_index('day').sort_index()
    if not pd.DatetimeIndex(global_table.cutoff).equals(global_table.index):
        raise ValueError('Alpha cutoff must equal calendar midnight')
    values = global_table[['G1', 'G2', *columns]].to_numpy(float)
    if not np.isfinite(values).all() or (global_table[columns].to_numpy() < 0).any():
        raise ValueError('Invalid saved alpha/scalars')
    for row in global_table.itertuples():
        maximum = max(0., row.G1, row.G2)
        exponent = [math.exp(value-maximum) for value in (0., row.G1, row.G2)]
        denominator = (exponent[0]+exponent[1])+exponent[2]
        expected = np.array([value/denominator for value in exponent])
        if not np.array_equal(expected, [row.a0, row.a1, row.a2]):
            raise ValueError('Saved alpha differs from fixed centre softmax scalars')
    actual = tables['alpha'].copy()
    if not {'ticker', 'day', *columns}.issubset(actual):
        raise ValueError('Missing per-paper alpha schema')
    actual['day'] = pd.to_datetime(actual.day)
    expected_keys = pd.MultiIndex.from_product([sorted(reference.ticker.unique()), dates])
    actual = actual.set_index(['ticker', 'day']).sort_index()
    if not actual.index.equals(expected_keys):
        raise ValueError('Per-paper alpha calendar incomplete/duplicate')
    expected = global_table[columns].reindex(actual.index.get_level_values(1)).to_numpy()
    if not np.array_equal(actual[columns].to_numpy(), expected):
        raise ValueError('Per-paper/global alpha disagreement')
    if not set(columns).issubset(masks):
        raise ValueError('Missing mask date weights')
    expected = global_table[columns].reindex(pd.DatetimeIndex(reference.den)).to_numpy()
    if not np.array_equal(masks[columns].to_numpy(), expected):
        raise ValueError('Mask/global calendar alpha disagreement')


def participant_evidence(reference, masks, directives, campaigns, expert, intents):
    column = 'participant'+str(expert)
    if column not in masks:
        raise ValueError('Missing participation mask column')
    selected = masks[column].notna().to_numpy()
    if not selected.any():
        return selected
    required = {'ticker', 'campaign_id', 'entry_time'}
    if not required.issubset(campaigns) or 'campaign_id' not in directives:
        raise ValueError('Active participation lacks campaign membership evidence')
    known = {(r.ticker, r.campaign_id) for r in campaigns.itertuples()}
    for index in np.flatnonzero(selected):
        row, directive = masks.iloc[index], directives.iloc[index]
        if ((row.ticker, row[column]) not in known or directive.position != 1
                or directive.campaign_id != row[column] or row['a'+str(expert)] <= 0):
            raise ValueError('Phantom/inactive/zero-alpha participant')
        previous = masks.iloc[index-1] if index > 0 else None
        changed = previous is None or previous.ticker != row.ticker or previous[column] != row[column]
        if changed:
            if (directive.kind != 'ENTRY' or not bool(directive.executed)
                    or pd.Timestamp(directive.entry_time) != pd.Timestamp(row.timestamp)
                    or pd.Timestamp(row.timestamp).year < 2015):
                raise ValueError('Participation appeared without actual new shadow entry')
            if (expert, row[column]) not in intents:
                raise ValueError('Participation has no accepted admission intent')
    return selected


def mixture_evidence(root, artifacts, reference):
    keys = {'masks', 'alpha', 'global_alpha', 'decisions'}
    for expert in (1, 2):
        keys.update({f'expert{expert}_positions', f'expert{expert}_directives',
                     f'expert{expert}_campaigns', f'expert{expert}_ledger'})
    tables = load_tables(root, artifacts, keys)
    masks = aligned(reference, tables['masks'], 'mixture masks')
    alpha_evidence(reference, masks, tables)
    closed_score_evidence(root, artifacts, tables)
    decisions = tables['decisions']
    intents = set()
    if not decisions.empty:
        if not {'expert', 'campaign_id', 'admission_intent'}.issubset(decisions):
            raise ValueError('Missing saved admission intent schema')
        intents = {(r.expert, r.campaign_id) for r in decisions.itertuples() if bool(r.admission_intent)}
    expected = np.zeros(len(reference))
    for expert in (1, 2):
        prefix = 'expert'+str(expert)
        positions = aligned(reference, tables[prefix+'_positions'], prefix+' positions', True, True)
        directives = aligned(reference, tables[prefix+'_directives'], prefix+' directives', True, True)
        same_positions(positions, directives, prefix)
        selected = participant_evidence(reference, masks, directives,
            tables[prefix+'_campaigns'], expert, intents)
        expected += masks['a'+str(expert)].to_numpy()*selected*positions.position.to_numpy()
    if not np.array_equal(reference.position.to_numpy(), expected):
        raise ValueError('Actual trace differs from accepted participating contributions')

"""Audit observed volume-clock witnesses and next-open instruction coverage."""
import numpy as np
import pandas as pd
from c110_saved_trace import same


def observed_step(state, raw, i, campaign):
    day = pd.Timestamp(raw.vremya.iloc[i]).normalize()
    entry_day = pd.Timestamp(campaign['entry']).normalize()
    if state['clock_start_date'] is None and day > entry_day:
        state['clock_start_date'] = day
    reason = None
    if state['clock_start_date'] is not None:
        v = float(raw.volume.iloc[i])
        p = ((float(raw.high.iloc[i])+float(raw.low.iloc[i]))+float(raw.close.iloc[i]))/3.
        c = float(raw.close.iloc[i])
        if not np.isfinite([v, p, c]).all():
            raise ValueError('Saved defined clock observation nonfinite')
        if v > 0:
            state['V'] += v
            state['S'] += p*v
            if not np.isfinite([state['V'], state['S']]).all():
                raise ValueError('Saved defined clock sums nonfinite')
            q, level = .10*float(campaign['Q0']), float(campaign['L_star'])
            if state['accepted']:
                reason = 'failure' if c < level else 'volume_release' if state['V'] >= 2*q else None
            elif state['V'] >= q:
                if c >= level and state['S']/state['V'] >= level:
                    state['accepted'], state['acceptance_bar'] = True, i
                else:
                    reason = 'acceptance_failure'
    return reason


def campaign_clock(rows, campaign, raw, fills):
    entry = int(campaign['entry_bar'])
    exit_ = int(campaign['exit_bar']) if campaign['status'] == 'closed' else len(raw)
    if rows.bar.tolist() != list(range(entry, exit_)):
        raise ValueError('Saved active volume clock row coverage differs')
    state = dict(V=0., S=0., accepted=False, acceptance_bar=None, clock_start_date=None)
    for row in rows.to_dict('records'):
        i = int(row['bar'])
        if pd.Timestamp(raw.vremya.iloc[i]) >= pd.Timestamp(campaign['cap']):
            raise ValueError('Saved clock advanced after mandatory cap-open')
        reason = observed_step(state, raw, i, campaign)
        for key, value in state.items():
            same(row[key], value, 'volume clock '+key)
        same(row['pending'], reason, 'observed release instruction')
        same(pd.Timestamp(row['decision_time']), pd.Timestamp(raw.vremya.iloc[i])+pd.Timedelta(minutes=10), 'clock availability')
        for key in ('old_x', 'new_x'):
            same(row[key], 1., 'active close units')
        if reason is not None and i+1 < exit_:
            raise ValueError('Saved pending release skipped next observed open')
    for key, value in state.items():
        same(campaign[key], value, 'final campaign clock '+key)
    if campaign['status'] == 'closed':
        exit_fill = fills.iloc[-1]
        cap_index = int(pd.DatetimeIndex(raw.vremya).searchsorted(pd.Timestamp(campaign['cap'])))
        if exit_ == cap_index:
            same(exit_fill.reason, 'cap', 'cap-open priority')
        elif not len(rows) or pd.isna(rows.iloc[-1].pending):
            raise ValueError('Undeclared early exit without observed release')
        else:
            same(exit_fill.reason, rows.iloc[-1].pending, 'clock next-open fill reason')


def verify_clocks(clock, campaigns, raw, ledger, name):
    if not name.endswith('-3'):
        if len(clock):
            raise ValueError('Learned B0-holding centre must not have a volume-clock policy')
        return
    if clock.duplicated(['source_id', 'bar']).any():
        raise ValueError('Duplicated volume-clock key')
    groups = clock.groupby('source_id', sort=False).indices
    fills = ledger.groupby('source_id', sort=False).indices
    if set(groups) != set(campaigns.source_id):
        raise ValueError('Missing/orphan full volume-clock campaign')
    for campaign in campaigns.to_dict('records'):
        source = campaign['source_id']
        campaign_clock(clock.iloc[groups[source]], campaign, raw, ledger.iloc[fills[source]])


def verify_instructions(instructions, decisions, clock):
    if instructions.duplicated(['source_id', 'bar', 'target']).any():
        raise ValueError('Duplicated pending directive')
    wanted = []
    selected = decisions.loc[(decisions.action == 'source')&decisions.selected.fillna(False)]
    for row in selected.itertuples(index=False):
        wanted.append((row.source_id, int(row.bar), 1, pd.Timestamp(row.decision_time), 'entry'))
    if len(clock):
        for row in clock.loc[clock.pending.notna()].itertuples(index=False):
            wanted.append((row.source_id, int(row.bar), 0, pd.Timestamp(row.decision_time), row.pending))
    actual = [(row.source_id, int(row.bar), int(row.target), pd.Timestamp(row.decision_time), row.reason)
              for row in instructions.itertuples(index=False)]
    if sorted(actual) != sorted(wanted):
        raise ValueError('Saved pending entry/release inventory differs')

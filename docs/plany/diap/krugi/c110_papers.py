"""One whole B0 paper per admitted source, independent of actual positions."""
import numpy as np
import pandas as pd
from c107_teacher import unit_excess
from c110_persistence import frame
from c110_spec import deadline
from c110_source import EVENT_COLUMNS

PAPER_FIELDS = ['sample_id', 'namespace', 'status', 'entry_bar', 'exit_bar', 'cap',
    'label_end', 'y_exc', 'nominal', 'rf_cost', 'ticks', 'utility', 'utility_ticks',
    'window_start', 'window_end']


def entry_bar(raw, event):
    entry = int(event['bar'])+1
    if pd.Timestamp(event['signal_date']) < pd.Timestamp('2014-01-01'):
        return None, 'prewarmup'
    if not bool(event['admission_ready']):
        return None, str(event['reason'])
    if entry >= len(raw):
        return None, 'no_fill'
    stamp = pd.Timestamp(raw.vremya.iloc[entry])
    if stamp < pd.Timestamp(event['signal_time']):
        raise ValueError('Paper entry before closed source availability')
    if stamp.normalize() != pd.Timestamp(event['signal_date']) or stamp.hour >= 18:
        return None, 'same_day_or_late_fill'
    if 'zapret_div' in raw and bool(raw.zapret_div.iloc[entry]):
        return None, 'div_ban'
    return entry, 'entry'


def paper_record(event):
    return dict(event, sample_id=event['source_id'], namespace='B0_whole_unit_paper',
        status='unexecuted', entry_bar=None, exit_bar=None, cap=pd.NaT,
        label_end=pd.NaT, y_exc=np.nan, nominal=np.nan, rf_cost=np.nan,
        ticks=None, utility=None, utility_ticks=None, window_start=None, window_end=None)


def finish_paper(raw, event, record, calendar, rates):
    entry, reason = entry_bar(raw, event)
    record['reason'] = reason
    if entry is None:
        return None
    cap = deadline(raw.vremya.iloc[entry], event['strategy'])
    exit_bar = int(raw.vremya.searchsorted(cap))
    record.update(entry_bar=entry, cap=cap, status='unfinished')
    if exit_bar >= len(raw):
        return None
    teacher = unit_excess(raw, calendar, rates, entry, exit_bar, campaign_id=record['sample_id'])
    for key in ('entry_bar', 'exit_bar', 'window_start', 'window_end', 'label_end',
                'y_exc', 'nominal', 'rf_cost', 'ticks'):
        record[key] = teacher[key]
    active = teacher['days'].eksp.to_numpy(float) > 0
    winning = (teacher['days'].net.to_numpy(float) > 0)&active
    utility = int(sum(int(2*w-a) for w, a in zip(winning.astype(int), active.astype(int))))
    record.update(status='closed', utility=utility, utility_ticks=1000000*utility)
    days = teacher['days'].copy()
    days['active'], days['win'] = active, winning
    days['utility'] = 2*winning.astype(np.int64)-active.astype(np.int64)
    return dict(days=days, ledger=teacher['ledger'])


def make_papers(contexts, generated, annual_rates, calendar=None, strategy=None):
    if calendar is None:
        calendar = pd.DatetimeIndex(np.unique(np.concatenate(
            [ctx['bars'].den.to_numpy() for ctx in contexts.values()])))
    samples, days, ledgers = [], [], []
    for ticker, context in sorted(contexts.items()):
        events = generated[ticker]['events']
        if strategy is not None:
            events = events[events.strategy == strategy]
        if events.source_id.duplicated().any() or events.signal_date.duplicated().any():
            raise ValueError('Paper support cannot duplicate a source ID/date')
        for event in events.to_dict('records'):
            record = paper_record(event)
            samples.append(record)
            result = finish_paper(context['bars'], event, record, calendar, annual_rates)
            if result is None:
                if record['entry_bar'] is not None:
                    bar = record['entry_bar']
                    ledgers.append(frame([dict(sample_id=record['sample_id'], ticker=ticker,
                        bar=bar, timestamp=context['bars'].vremya.iloc[bar], old_x=0., x=1.,
                        delta_x=1., fee=.0005, reason='paper_entry')]))
                continue
            for key, destination in (('days', days), ('ledger', ledgers)):
                value = result[key].copy()
                value.insert(0, 'sample_id', record['sample_id'])
                value.insert(0, 'ticker', ticker)
                destination.append(value)
    return dict(samples=frame(samples, EVENT_COLUMNS+PAPER_FIELDS),
        paper_days=pd.concat(days, ignore_index=True) if days else pd.DataFrame(columns=[
            'ticker', 'sample_id', 'den', 'net', 'eksp', 'annual_rate', 'calendar_gap',
            'rf_unit', 'rf_cost', 'excess', 'active', 'win', 'utility', 'own_day']),
        paper_ledger=pd.concat(ledgers, ignore_index=True) if ledgers else pd.DataFrame(columns=[
            'ticker', 'sample_id', 'bar', 'timestamp', 'old_x', 'x', 'delta_x', 'fee', 'reason']))

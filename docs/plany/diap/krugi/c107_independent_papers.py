"""Independent fixed population and passive teacher campaigns; no model input."""
import math
import pandas as pd
from c107_independent_teacher import window_excess


def barriers(row, name, parameter=None):
    if not row['ready']:
        h = 2 if name.endswith('-2') else int(parameter or 3) if name.endswith('-1') else 3
        return dict(eligible=False, paper=False, lower=math.nan, target=math.nan, deadline_days=h)
    levels, c, w = row['levels'], row['C'], row['W']
    a, z = levels['A'], levels['P'] if name.startswith('S5') else w
    if name.endswith('-1'):
        h = 3 if parameter is None else int(parameter)
        return dict(eligible=c < z, paper=c < z, lower=c-a, target=z, deadline_days=h)
    if name.endswith('-2'):
        return dict(eligible=z < c < z+2*a, paper=z < c < z+2*a,
                    lower=z-.5*a, target=z+2*a, deadline_days=2)
    stop = levels['S2'] if name.startswith('S5') else w-a
    ready = bool(row['joint_ready']) and math.isfinite(stop) and stop > 0
    return dict(eligible=ready and stop < c < z, paper=ready,
                lower=stop, target=math.inf, deadline_days=3)


def paper_exit(raw, entry, lower, target, days):
    times = pd.DatetimeIndex(raw['vremya'])
    day = times[entry].normalize()
    cap = min(day+pd.offsets.BDay(days)+pd.Timedelta(hours=18),
              day+pd.offsets.BDay(6)+pd.Timedelta(hours=10))
    close, volume = raw['close'].to_numpy(float), raw['volume'].to_numpy(float)
    pending = False
    for i in range(entry, len(raw)):
        if times[i] >= cap or pending:
            return i
        if volume[i] > 0 and (close[i] <= lower or close[i] >= target):
            pending = True
    return None


def _paper(raw, row, name, calendar, rates):
    sample = '{}|H{}|{}|{}'.format(name, row['deadline_days'], row['ticker'], row['signal_time'].isoformat())
    record = dict(sample_id=sample, ticker=row['ticker'], signal_time=row['signal_time'],
        centre_id=name, defined=bool(row['ready']), ready=bool(row['ready']),
        paper_eligible=bool(row['paper']), signal_bar=row['signal_bar'], day=row['day'],
        lower=row['lower'], target=row['target'],
        deadline_days=row['deadline_days'], status='unexecuted', entry_bar=None, exit_bar=None,
        label_end=pd.NaT, y_exc=math.nan, ticks=None, window_start=None, window_end=None)
    features = row['features'] if row['features'] is not None else [math.nan]*8
    record.update({'x'+str(i): features[i] for i in range(8)})
    if not row['paper']:
        return record, None
    entry = int(row['signal_bar'])+1
    if entry >= len(raw):
        return record, None
    time = pd.Timestamp(raw.iloc[entry]['vremya'])
    if time.normalize() != row['day'] or time >= row['day']+pd.Timedelta(hours=18):
        return record, None
    if bool(raw.iloc[entry].get('zapret_div', False)):
        return record, None
    record.update(status='unfinished', entry_bar=entry)
    exit_bar = paper_exit(raw, entry, row['lower'], row['target'], row['deadline_days'])
    if exit_bar is None:
        return record, None
    result = window_excess(raw, calendar, rates, entry, exit_bar, campaign_id=sample)
    record.update(status='closed', exit_bar=exit_bar,
        **{k: result[k] for k in ('label_end', 'y_exc', 'ticks', 'window_start', 'window_end', 'nominal', 'rf_cost')})
    record['ticks'] = str(record['ticks'])
    days = result['days'].copy()
    days['sample_id'] = sample
    days['own_day'] = days['den'].isin(pd.DatetimeIndex(raw['vremya']).normalize().unique())
    return record, days


def build_papers(frames, clocks, name, calendar, rates, parameter=None, ablation=False):
    opportunities, papers, day_parts, ledger = [], [], [], []
    for row in clocks:
        row = dict(row, **barriers(row, name, parameter))
        if ablation and row['features'] is not None:
            feature = list(row['features'])
            for i in ((3, 5) if name.endswith('-1') else (5, 6) if name.endswith('-2') else ()):
                feature[i] = 0.
            row['features'] = feature
        record, days = _paper(frames[row['ticker']], row, name, calendar, rates)
        row['sample_id'] = record['sample_id']
        opportunities.append(row)
        papers.append(record)
        for key, old, target in [('entry_bar', 0., 1.), ('exit_bar', 1., 0.)]:
            if record[key] is not None:
                bar = int(record[key])
                ledger.append(dict(sample_id=record['sample_id'], ticker=row['ticker'], bar=bar,
                    timestamp=frames[row['ticker']].iloc[bar]['vremya'], old_x=old, x=target,
                    delta_x=target-old, fee=.0005, reason=key))
        if days is not None:
            day_parts.append(days.loc[days['own_day']])
    columns = ['sample_id', 'ticker', 'signal_time', 'centre_id', 'defined', 'lower', 'target',
               'deadline_days', 'status', 'entry_bar', 'exit_bar', 'label_end', 'y_exc', 'ticks',
               'window_start', 'window_end', 'ready', 'paper_eligible', 'signal_bar', 'day']+['x'+str(i) for i in range(8)]
    paper_frame = pd.DataFrame(papers, columns=list(dict.fromkeys(columns+['nominal', 'rf_cost'])))
    day_frame = pd.concat(day_parts, ignore_index=True) if day_parts else pd.DataFrame(columns=[
        'sample_id', 'den', 'net', 'eksp', 'calendar_gap', 'annual_rate', 'rf_unit', 'rf_cost', 'excess', 'own_day'])
    return opportunities, paper_frame, day_frame, pd.DataFrame(ledger, columns=[
        'sample_id', 'ticker', 'bar', 'timestamp', 'old_x', 'x', 'delta_x', 'fee', 'reason'])

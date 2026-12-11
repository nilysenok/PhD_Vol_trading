"""Passive-paper virtual nodes; actual learned exits never feed this pool."""
import numpy as np
import pandas as pd
from c108_context import snapshot
from c108_models import bin_features
from c108_teacher import paired_values


def node_features(row, current, clock):
    if not row['ready']:
        return None
    a = float(current['A'])
    c = float(row['C'])
    entry, cap = pd.Timestamp(current['entry']), pd.Timestamp(current['cap'])
    values = list(row['features']) + [(c-current['lower'])/a,
        (current['target']-c)/a, (cap-pd.Timestamp(clock)).total_seconds()/86400.,
        (pd.Timestamp(clock)-entry).total_seconds()/86400.]
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite defined continuation feature')
    return values


def virtual_nodes(raw, entry, exit_, cap):
    times = pd.to_datetime(raw.vremya)
    first = times.iloc[int(entry)].normalize()
    for i in range(int(entry), int(exit_)):
        if float(raw.volume.iloc[i]) <= 0:
            continue
        clock = times.iloc[i]+pd.Timedelta(minutes=10)
        hours = range(13, 18) if clock.normalize() == first else range(12, 18)
        if (clock.minute == 0 and clock.hour in hours and
                clock > times.iloc[int(entry)] and clock < pd.Timestamp(cap)):
            yield i, clock


def continuation_samples(market, name, paper, *, context=None):
    context = paper['context'] if context is None else context
    records, exit_days = [], []
    closed = paper['samples'].loc[paper['samples'].status == 'closed']
    for sample in closed.to_dict('records'):
        raw, parent = context['bars'][sample['ticker']], paper['teachers'][sample['sample_id']]
        entry, exit_ = int(sample['entry_bar']), int(sample['exit_bar'])
        current = dict(sample, entry=raw.vremya.iloc[entry])
        for i, clock in virtual_nodes(raw, entry, exit_, sample['cap']):
            # Forced price exit at this close takes priority over a virtual node.
            price = float(raw.close.iloc[i])
            if price <= sample['lower'] or price >= sample['target']:
                continue
            features = node_features(snapshot(context, clock)[sample['ticker']], current, clock)
            if features is None:
                continue
            teacher = paired_values(raw, context['calendar'], market['stavka'], entry,
                exit_, min(i+1, exit_), parent=parent, campaign_id=sample['sample_id'])
            node_id = sample['sample_id']+'|CONT|'+clock.isoformat()
            parent_fields = {key: value for key, value in sample.items()
                             if key not in ('peer_details', 'peer_ids')}
            record = dict(parent_fields, sample_id=node_id, paper_id=sample['sample_id'],
                namespace='passive_paired_continuation', node_time=clock, node_bar=i,
                exit_next_bar=i+1, y_cont=teacher['y_cont'], y_keep=teacher['y_keep'],
                y_exit=teacher['y_exit'], label_end=teacher['label_end'],
                cont_ticks=str(teacher['ticks']), exit_window_start=teacher['window_start'],
                exit_window_end=teacher['window_end'])
            record.update({f'x{j}': value for j, value in enumerate(features)})
            record.update({f'b{j}': int(value) for j, value in enumerate(bin_features([features], 'CONT')[0])})
            records.append(record)
            day = teacher['exit_day_rows'].copy()
            day.insert(0, 'sample_id', node_id)
            exit_days.append(day)
    return dict(nodes=pd.DataFrame(records), node_exit_days=pd.concat(exit_days,
        ignore_index=True) if exit_days else pd.DataFrame())

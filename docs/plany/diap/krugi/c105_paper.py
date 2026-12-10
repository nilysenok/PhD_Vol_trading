"""Counterfactual closed-price episodes ONLY; never actual position/PnL."""
import numpy as np
import pandas as pd
from c104_patterns import six_weekday_cap
from c105_context import prepare
from c105_models import price_bin


def episode_from_signal(context, ticker, signal):
    b, levels = context['bars'], context['levels']
    entry = signal+1
    row, level = b.iloc[signal], levels.iloc[signal]
    if entry >= len(b) or b.den.iloc[entry] != row.den:
        return None
    cap = six_weekday_cap(b.vremya.iloc[entry])
    cap_fill = int(b.vremya.searchsorted(cap))
    ident = (str(ticker), row.vremya.isoformat())
    result = dict(episode_id=ident, namespace='counterfactual_gross_price',
        signal_bar=int(signal), signal_time=row.decision_time, entry_time=b.vremya.iloc[entry],
        label_end=None, cap=cap, R1=float(level.R1), S1=float(level.S1), A=float(level.A),
        prices=[float(b.open.iloc[entry])], transitions=[], nodes=[])
    previous = dict(k=0, b=price_bin(row.close, level.R1, level.A), fill=entry)
    result['nodes'].append(dict(previous, signal_bar=int(signal)))
    for i in range(entry, len(b)):
        if b.vremya.iloc[i] >= cap:
            finish_transition(result, previous, b, i, None, True)
            return result
        current = b.iloc[i]
        if cap_fill < len(b) and current.decision_time >= b.vremya.iloc[cap_fill]:
            finish_transition(result, previous, b, cap_fill, None, True)
            return result
        if current.vplus <= 0:
            continue
        fill = i+1
        if fill >= len(b):
            break
        k = previous['k']+1
        terminal = k == 12 or current.close <= level.S1 or b.vremya.iloc[fill] >= cap
        node = dict(k=k, b=price_bin(current.close, level.R1, level.A), fill=fill)
        finish_transition(result, previous, b, fill, node, terminal)
        result['nodes'].append(dict(node, signal_bar=int(i)))
        if terminal:
            return result
        previous = node
    return result


def finish_transition(episode, previous, bars, fill, node, terminal):
    old = float(bars.open.iloc[previous['fill']])
    price = float(bars.open.iloc[fill])
    with np.errstate(divide='ignore', invalid='ignore'):
        reward = float(np.log(np.divide(price, old)))
    episode['prices'].append(price)
    episode['transitions'].append(dict(k=int(previous['k']), b=int(previous['b']),
        g=reward, next_b=None if terminal else int(node['b']), terminal=bool(terminal),
        from_fill=int(previous['fill']), to_fill=int(fill), fill_time=bars.vremya.iloc[fill]))
    if terminal:
        episode['label_end'] = bars.vremya.iloc[fill]


def episodes(raw, ticker, context=None):
    context = prepare(raw) if context is None else context
    b, levels = context['bars'], context['levels']
    used, out = set(), []
    for i in range(1, len(b)):
        row, level = b.iloc[i], levels.iloc[i]
        standard = row.den.weekday() < 5 and 600 <= row.minute < 1140
        previous = int(context['previous_standard'][i])
        if (row.den in used or not standard or row.vplus <= 0 or not level.ready or previous < 0):
            continue
        if b.close.iloc[previous] <= level.R1 < row.close:
            used.add(row.den)
            episode = episode_from_signal(context, ticker, i)
            if episode is not None:
                out.append(episode)
    return out


def journal(episodes_):
    """Flat persisted evidence; paper namespace cannot masquerade as executions."""
    labels, transitions, nodes = [], [], []
    for item in episodes_:
        common = dict(episode_id='|'.join(item['episode_id']),
                      namespace=item['namespace'], label_end=item['label_end'])
        labels.append(dict(common, signal_time=item['signal_time'], entry_time=item['entry_time'],
            cap=item['cap'], R1=item['R1'], S1=item['S1'], A=item['A'], prices=item['prices']))
        transitions.extend(dict(common, **row) for row in item['transitions'])
        nodes.extend(dict(common, **row) for row in item['nodes'])
    return dict(paper_labels=pd.DataFrame(labels), paper_transitions=pd.DataFrame(transitions),
                paper_nodes=pd.DataFrame(nodes))

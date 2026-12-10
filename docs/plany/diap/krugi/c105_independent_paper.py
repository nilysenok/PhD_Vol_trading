"""Own counterfactual C105 price episodes; no author labels or actual trades."""
import numpy as np
import pandas as pd
from c105_independent_context import prepare
from c105_independent_models import price_bin


def cap_time(entry):
    date, count = pd.Timestamp(entry).normalize(), 0
    while count < 6:
        date += pd.Timedelta(days=1)
        count += date.weekday() < 5
    return date+pd.Timedelta(hours=10)


def from_signal(ctx, ticker, signal):
    b, level = ctx['bars'], ctx['levels'].iloc[signal]
    entry = signal+1
    if entry >= len(b) or b.den.iloc[entry] != b.den.iloc[signal]:
        return None
    cap = cap_time(b.vremya.iloc[entry])
    deadline = np.flatnonzero(b.vremya.ge(cap).to_numpy())
    deadline = int(deadline[0]) if len(deadline) else None
    e = dict(episode_id=(str(ticker), b.vremya.iloc[signal].isoformat()),
             signal_time=b.decision_time.iloc[signal], entry_time=b.vremya.iloc[entry],
             label_end=None, cap=cap, R1=float(level.R1), S1=float(level.S1), A=float(level.A),
             prices=[float(b.open.iloc[entry])], transitions=[], nodes=[])
    state = dict(k=0, b=price_bin(b.close.iloc[signal], level.R1, level.A), fill=entry)
    e['nodes'].append(dict(state, signal_bar=signal))
    for j in range(entry, len(b)):
        at_cap = deadline is not None and b.decision_time.iloc[j] >= b.vremya.iloc[deadline]
        if at_cap:
            record(e, state, b, deadline, None)
            break
        if b.vplus.iloc[j] <= 0 or j+1 == len(b):
            continue
        node = dict(k=state['k']+1, b=price_bin(b.close.iloc[j], level.R1, level.A), fill=j+1)
        terminal = node['k'] == 12 or b.close.iloc[j] <= level.S1 or b.vremya.iloc[j+1] >= cap
        record(e, state, b, j+1, None if terminal else node)
        e['nodes'].append(dict(node, signal_bar=j))
        if terminal:
            break
        state = node
    return e


def record(episode, old, bars, fill, next_state):
    price = float(bars.open.iloc[fill])
    episode['prices'].append(price)
    episode['transitions'].append(dict(k=old['k'], b=old['b'],
        g=float(np.log(price/bars.open.iloc[old['fill']])),
        next_b=None if next_state is None else next_state['b'], terminal=next_state is None,
        from_fill=old['fill'], to_fill=fill, fill_time=bars.vremya.iloc[fill]))
    if next_state is None:
        episode['label_end'] = bars.vremya.iloc[fill]


def episodes(raw, ticker, context=None):
    ctx = prepare(raw) if context is None else context
    b, used, out = ctx['bars'], set(), []
    for i, row in b.iterrows():
        previous, level = ctx['previous_standard'][i], ctx['levels'].iloc[i]
        if previous < 0 or row.den in used or row.vplus <= 0 or not level.ready:
            continue
        if b.close.iloc[previous] <= level.R1 < row.close:
            used.add(row.den)
            episode = from_signal(ctx, ticker, i)
            if episode is not None:
                out.append(episode)
    return out

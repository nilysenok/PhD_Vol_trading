"""Pure fixed-sign HMM and closed-price Bellman policy, never volatility."""
import numpy as np
import pandas as pd


def hmm_step(state, close, positive=True, ablation=False):
    out = dict(dict(price=None, sign=None, pi=.5, n=0), **state)
    if not positive:
        return out
    if not np.isfinite(close):
        raise ValueError('Nonfinite observed positive close')
    previous = out['price']
    out['price'] = float(close)
    if previous is None or close == previous:
        return out
    sign = 1 if close > previous else -1
    old_sign = out['sign']
    out['sign'] = sign
    if old_sign is None:
        return out
    plus_u = .7 if ablation else (.8 if old_sign > 0 else .6)
    plus_b = .5 if ablation else (.2 if old_sign > 0 else .8)
    lu, lb = (plus_u, plus_b) if sign > 0 else (1-plus_u, 1-plus_b)
    prior = .05+.90*out['pi']
    out.update(pi=prior*lu/(prior*lu+(1-prior)*lb), n=out['n']+1)
    return out


def price_bin(close, r1, amplitude):
    z = (close-r1)/amplitude
    if not np.isfinite(z):
        raise ValueError('Undefined Bellman price coordinate')
    return int(np.searchsorted((0., .25, .50), z, side='right'))


def selected_episodes(episodes, fit_time, N):
    cutoff = pd.Timestamp(fit_time).normalize()
    closed = [x for x in episodes if x.get('label_end') is not None
              and pd.notna(x['label_end']) and pd.Timestamp(x['label_end']) < cutoff]
    closed.sort(key=lambda x: (pd.Timestamp(x['label_end']),
        pd.Timestamp(x['entry_time']), tuple(x['episode_id'])))
    return closed[-int(N):]


def fit_bellman(episodes, fit_time, N=120, ablation=False):
    selected = selected_episodes(episodes, fit_time, N)
    shape = (12, 4)
    result = dict(valid=False, reason='cold', Q=np.zeros(shape), V=np.zeros(shape),
        n=np.zeros(shape, dtype=int), selected_ids=[x['episode_id'] for x in selected],
        label_ends=[x['label_end'] for x in selected], fit_time=pd.Timestamp(fit_time).normalize())
    if len(selected) < 60:
        return result
    transitions = {}
    for episode in selected:
        prices = np.asarray(episode['prices'], float)
        rows = episode['transitions']
        if (not np.isfinite(prices).all() or (prices <= 0).any()
                or any(not np.isfinite(t['g']) for t in rows)):
            result['reason'] = 'nonfinite_selected_episode'
            return result
        for row in rows:
            key = (int(row['k']), 0 if ablation else int(row['b']))
            transitions.setdefault(key, []).append(row)
    q, v, counts = result['Q'], result['V'], result['n']
    for k in range(11, -1, -1):
        for b in range(1 if ablation else 4):
            rows = transitions.get((k, b), [])
            counts[k, b] = len(rows)
            if len(rows) < 5:
                continue
            terms = [t['g']+(0. if t['terminal'] else v[k+1, 0 if ablation else t['next_b']])
                     for t in rows]
            q[k, b] = np.mean(terms)
            v[k, b] = max(0., q[k, b])
    if ablation:
        q[:, :] = q[:, :1]
        v[:, :] = v[:, :1]
        counts[:, :] = counts[:, :1]
    if not np.isfinite(q).all() or not np.isfinite(v).all():
        result['reason'] = 'nonfinite_supported_table'
        return result
    result.update(valid=True, reason='ok')
    return result

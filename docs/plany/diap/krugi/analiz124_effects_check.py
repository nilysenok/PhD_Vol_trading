"""Diagnostic reductions on C124 archived fills, never orders or callbacks."""
from collections import Counter
from fractions import Fraction
from math import fsum
from statistics import median
import json

import pandas as pd

EPS = 2e-12
SECTIONS = {'1': ('EARLY', 'NOPEER'), '2': ('NEUTRAL',), '3': ('UNCOND',)}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def support(keys):
    counts = []
    for old in (True, False):
        group = [(t, at.date()) for t, at in keys if (at.year <= 2018) == old]
        counts.extend([len({d for _, d in group}), len({t for t, _ in group})])
    return counts


def populations(t):
    return t.groupby(['ticker', t.vhod.dt.normalize().rename('date')]).agg(
        first=('vhod', 'min'), net=('rezultat', 'sum'), rest=('rest', 'sum'))


def pair(a, b):
    merged = populations(a).join(populations(b), how='outer', lsuffix='_a', rsuffix='_b')
    out = {}
    for k, choose in dict(common=merged.first_a.notna() & merged.first_b.notna(),
                          candidate=merged.first_b.isna(), control=merged.first_a.isna(),
                          earlier=merged.first_a < merged.first_b,
                          later=merged.first_a > merged.first_b,
                          same=merged.first_a == merged.first_b).items():
        sub = merged.loc[choose]
        out[k] = dict(n=len(sub), a=fsum(sub.net_a.dropna()), b=fsum(sub.net_b.dropna()),
                      a_rest=fsum(sub.rest_a.dropna()), b_rest=fsum(sub.rest_b.dropna()))
    for field in out['common']:
        parts = fsum(out[k][field] for k in ('earlier', 'same', 'later'))
        require(abs(parts-out['common'][field]) <= EPS, 'common partition')
    return out


def reasons(tables):
    by_year = {str(y): {} for y in range(2015, 2022)}
    for tab in ('probes', 'decisions', 'orders', 'ledger'):
        for r in tables[tab].itertuples():
            year = str((r.timestamp if tab in ('probes', 'ledger') else r.decision_time).year)
            key = (r.kind if tab == 'probes' else r.route)+'/'+(r.status if tab == 'orders' else r.reason)
            counts = by_year[year].setdefault(tab, {})
            counts[key] = counts.get(key, 0)+1
    return by_year


def entry_routes(tab):
    rows = tab['ledger']
    return {(r.ticker, r.timestamp): r.route for r in rows.itertuples() if r.reason == 'entry'}


def early_effect(a, ref, control, result):
    first = {k for k, v in entry_routes(a).items() if v == 'EARLY'}
    second = set(entry_routes(a)) ^ set(entry_routes(control))
    day_cost = a['cost']
    selected = []
    by_day = {(r.ticker, r.vhod.normalize()): r for r in ref['trades'].itertuples()}
    nominal = []
    occupied = []
    for row in a['trades'].itertuples():
        if (row.ticker, row.vhod) not in first:
            continue
        nominal.append(row.rezultat)
        times = day_cost[row.ticker]
        begin = row.vhod.normalize()
        end = row.vyhod.normalize() if pd.notna(row.vyhod) else times.index.max()
        selected.extend(times.loc[begin:end])
        other = by_day.get((row.ticker, begin))
        if other is not None:
            occupied.append(other.rezultat)
    require(len(nominal) == len(first), 'early campaign identity')
    result.update(early_X=fsum(nominal)-fsum(selected))
    return first, second, dict(early_net=fsum(nominal), early_cost=fsum(selected),
                               same_pair_REF_n=len(occupied), same_pair_REF_net=fsum(occupied),
                               new_early_n=len(first)-len(occupied))


def replacements(tab):
    swaps = {}
    for p in tab['probes'].itertuples():
        if p.reason == 'swap':
            day = p.timestamp.normalize()
            require(day not in swaps, 'two replacements')
            swaps[day] = json.loads(p.witness)
    bought = {at.normalize(): (t, at) for (t, at), v in entry_routes(tab).items() if v == 'SWAP'}
    require(all(t == swaps[d]['add'] for d, (t, _) in bought.items()), 'swap fill linkage')
    return swaps, bought


def rotation_effect(a, ref, neutral, result, groups):
    swaps, bought = replacements(a)
    rivals, other = replacements(neutral)
    old = set(populations(ref['trades']).index)
    first = {(t, at) for day, (t, at) in bought.items() if (t, day) not in old}
    both = swaps.keys() & rivals.keys()
    leaders = {d for d in both if swaps[d]['out'] == rivals[d]['out']}
    filled = leaders & bought.keys() & other.keys()
    distinct = {d for d in filled if bought[d][0] != other[d][0]}
    second = {bought[d] for d in distinct}
    result.update(replaced_net=groups['candidate']['a']-groups['control']['b'])
    def equal_pool(days):
        return sum(swaps[d]['P'].keys() == rivals[d]['P'].keys() for d in days)
    return first, second, dict(swaps=len(swaps), filled=len(bought), unfilled=len(swaps)-len(bought),
                               joint=len(both), joint_P=equal_pool(both), same_leader=len(leaders),
                               same_leader_filled=len(filled), same_choice=len(filled)-len(distinct),
                               distinct=len(distinct), distinct_P=equal_pool(distinct))


def early_sales(tab):
    rows = tab['ledger']
    bought = {(t, at.normalize()): (t, at) for t, at in entry_routes(tab)}
    return {bought[r.ticker, r.timestamp.normalize()] for r in rows.itertuples() if r.reason == 'early_exit'}


def protection_effect(a, ref, uncond, result):
    first = early_sales(a) & ref['carried'].keys()
    second = early_sales(uncond) & a['carried'].keys()
    gains = lambda tab: {(r.ticker, r.vhod): r.rezultat for r in tab['trades'].itertuples()}
    mine, base = gains(a), gains(ref)
    delta = [mine[k]-base[k] for k in first]
    result.update(prevented=fsum(delta), gap_ref=fsum(ref['carried'][k] for k in first))
    detail = dict(saved=fsum(v for v in delta if v > 0), missed=fsum(v for v in delta if v < 0),
                  more=sum(v > 0 for v in delta), less=sum(v < 0 for v in delta),
                  carried=len(a['carried']), entries=len(mine))
    for label, tab in [('policy', a), ('UNCOND', uncond)]:
        reasons_seen = Counter()
        for row in tab['probes'].itertuples():
            witness = json.loads(row.witness)
            reasons_seen[row.reason] += 1
            if row.reason in ('sell', 'keep'):
                x = Fraction(witness['own'])
                med = median(Fraction(v) for v in witness['g'].values())
                reasons_seen['peer_blocks'] += int(x < 1 and x >= med)
        reasons_seen['sell_unfilled'] = reasons_seen['sell'] - len(early_sales(tab))
        require(reasons_seen['sell_unfilled'] >= 0, 'unexplained early sale')
        detail[label] = dict(reasons_seen)
    return first, second, detail


def primary(m, ctrl, strategy):
    gates = dict(sharpe=m['sharpe_ew'] >= 1.5, measure=m['mera'] <= ctrl['mera'],
                 drawdown=m['prosadka_pct'] >= ctrl['prosadka_pct'],
                 years=len(m['years']) == 7 and min(m['years'].values()) > 0,
                 without_best5=m['without_best5'] >= (0.7 if strategy == 'S5' else 1.))
    require(gates == m['primary_screen'], 'saved gate differs')
    return gates


def evaluate(books, data):
    effects, details = {}, {}
    for s in ('S5', 'S6'):
        ref, ctrl = 'REF118-'+s, 'CTRL-'+s
        for num, labels in SECTIONS.items():
            name = s+'-'+num
            a = data[name]
            compare = [ref, ctrl]+[label+'-'+s for label in labels]
            group = {k: pair(a['trades'], data[k]['trades']) for k in compare}
            result = {}
            benchmark = compare[-1]
            x = books[name]['X']
            gates = dict(nonempty=all(books[k]['tr'] > 0 for k in [name]+compare),
                         vs_diagnostic=x > books[benchmark]['X']+EPS)
            if num in ('1', '2'):
                gates.update(vs_ref=x > books[ref]['X']+EPS, K=books[name]['K'] > books[ref]['K']+EPS)
            inputs = a, data[ref], data[benchmark], result
            if num == '1':
                n1, n2, info = early_effect(*inputs)
                gates.update(early=result['early_X'] > EPS, standalone=books['EARLY-'+s]['X'] > EPS)
            if num == '2':
                n1, n2, info = rotation_effect(*inputs, group[ref])
                gates.update(replaced=result['replaced_net'] > EPS)
            if num == '3':
                n1, n2, info = protection_effect(*inputs)
                depth = lambda k: abs(data[k]['metrics']['prosadka_pct'])
                gates.update(K=books[name]['K'] >= books[ref]['K'], DD=depth(name) < depth(ref)-EPS)
                info.update(X_change=x-books[ref]['X'])
            result.update(n1=support(n1), n2=support(n2))
            adequate = all(x >= y for k in ('n1', 'n2') for x, y in zip(result[k], (20, 5, 20, 5)))
            status = 'INCONCLUSIVE' if not adequate else 'PASS' if all(gates.values()) else 'FAIL'
            extra = dict(primary=primary(a['metrics'], data[ctrl]['metrics'], s), economic=gates,
                         supported=adequate, status=status, pairs=group, analysis=info)
            for k, rows in (('n1', n1), ('n2', n2)):
                extra[k] = sorted((t, at.isoformat()) for t, at in rows)
            effects[name], details[name] = result, extra
    return effects, details

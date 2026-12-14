"""Archived C125 action populations and falsification gates. No policy imports."""
from collections import Counter
from math import fsum

import pandas as pd

from analiz124_effects_check import EPS, pair, primary, require, support

MATCH = ('RECLAIM','GAPUP','OPENFLOW')
YEARS = tuple(str(y) for y in range(2015,2022))


def traces(tables, trades):
    """Check links in published traces, retaining signals BEFORE state filters."""
    evening, ev, dec, orders, ledger = [tables[k] for k in ('evening','events','decisions','orders','ledger')]
    sig, dates = {}, {}
    for r in ev.itertuples():
        day = pd.Timestamp(r.signal_date)
        require(day == day.normalize() and r.signal_time == day+pd.Timedelta(minutes=1070), 'signal time')
        require(r.source_id not in sig, 'duplicate source_id')
        sig[r.source_id] = (r.ticker, day)
        dates[r.source_id] = day.year
    require(len(sig) == len(set(sig.values())), 'duplicate event key')
    require(not evening.duplicated(['ticker','day']).any(), 'duplicate evening row')
    accepted = {(r.ticker, pd.Timestamp(r.day)) for r in evening.itertuples() if r.admitted}
    require(accepted == set(sig.values()), 'evening vs events')
    require(set(dec.source_id) == sig.keys() and dec.source_id.is_unique, 'decision linkage')
    selected = {r.source_id for r in dec.itertuples() if r.selected}
    require(set(orders.source_id) == selected and orders.source_id.is_unique, 'order linkage')
    filled = set(orders.loc[orders.status=='filled','source_id'])
    entries = {r.source_id:(r.ticker,r.timestamp) for r in ledger.itertuples() if r.reason=='entry'}
    require(entries.keys() == filled and len(entries) == len(trades) == int((ledger.reason=='entry').sum()),
            'entry count')
    require(set(entries.values()) == set(zip(trades.ticker,trades.vhod)), 'entry identities')
    for source,(ticker,at) in entries.items():
        require(sig[source] == (ticker,at.normalize()), 'entry mismatch')
    counts = {y:{} for y in YEARS}
    for key, group, stamps, reason in [
        ('evening', evening, evening.day, evening.reason),
        ('decisions', dec, dec.decision_time, dec.reason),
        ('orders', orders, None, orders.status),
        ('ledger', ledger, ledger.timestamp, ledger.reason)]:
        ys = stamps.map(lambda s:pd.Timestamp(s).year) if stamps is not None else group.source_id.map(dates)
        require(ys.isin(range(2014,2022)).all(), 'year out of range')
        for year in counts:
            counts[year][key] = dict(Counter(reason.loc[ys == int(year)]))
    signals = {k for k in sig.values() if k[1].year >= 2015}
    return signals, counts


def purchases(table):
    amount = {(r.ticker,r.vhod.normalize()):float(r.rezultat) for r in table['trades'].itertuples()}
    require(len(amount)==len(table['trades']) and amount.keys() <= table['signals'], 'non-unique/absent source')
    return amount


def partitions(centre, reference, control, matched, vs_ref):
    a, r, b = map(purchases,(centre,reference,control))
    require(centre['signals'] <= control['signals'], 'centre not nested in diagnostic signals')
    outside = a.keys()-r.keys()
    excluded = b.keys()-a.keys()
    groups = dict(raw_new=outside-reference['signals'], blocked_ref=outside & reference['signals'],
                  direct=excluded-centre['signals'], indirect=excluded & centre['signals'])
    effect = dict(n1=support(a), n2=support(excluded), n3=support(outside), n4=support(groups['raw_new']))
    keys = {}
    for key,group in groups.items():
        money = a if key in ('raw_new','blocked_ref') else b
        effect[key] = len(group)
        effect[key+'_net'] = fsum(money[i] for i in group)
        keys[key] = sorted((t,str(d.date())) for t,d in group)
    for left,right,pop,label in [('raw_new','blocked_ref',vs_ref['candidate'],'a'),
                                ('direct','indirect',matched['control'],'b')]:
        require(effect[left]+effect[right] == pop['n'], 'pair count')
        require(abs(effect[left+'_net']+effect[right+'_net']-pop[label]) <= EPS, 'pair amount')
    return effect, keys


def criteria(num, own, diag, effect, depth, other_depth):
    gates = dict(nonempty=min(own['tr'],diag['tr']) > 0, X=own['X'] > EPS,
                 K=own['K'] > EPS, vs_X=own['X']-diag['X'] > EPS,
                 vs_K=own['K']-diag['K'] > EPS)
    if num == 3:
        gates['DD'] = abs(depth) < abs(other_depth)-EPS
    supported = all(x >= target for k in ('n1','n2','n3')
                    for x,target in zip(effect[k],(20,5,20,5)))
    status = 'INCONCLUSIVE' if not supported else 'PASS' if all(gates.values()) else 'FAIL'
    return gates, supported, status


def compare(books, tables):
    effects, details = {}, {}
    for strategy in ('S5','S6'):
        ref, baseline = 'REF118-'+strategy, 'CTRL-'+strategy
        for num, label in enumerate(MATCH,1):
            name = strategy+'-'+str(num)
            control = label+'-'+strategy
            a, b = tables[name], tables[control]
            pairs = {k:pair(a['trades'],tables[k]['trades']) for k in (control,ref,baseline)}
            effect, keys = partitions(a,tables[ref],b,pairs[control],pairs[ref])
            gates,supported,status = criteria(num, books[name],books[control],effect,
                                             a['metrics']['prosadka_pct'], b['metrics']['prosadka_pct'])
            p = primary(a['metrics'],tables[baseline]['metrics'],strategy)
            details[name] = dict(primary=p, economic=gates, supported=supported, status=status,
                                 eligible=all(p.values()) and status=='PASS', pairs=pairs, analysis=keys)
            effects[name] = effect
    return effects, details

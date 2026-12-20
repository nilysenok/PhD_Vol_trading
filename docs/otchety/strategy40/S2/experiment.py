"""One registered round per invocation, no implicit sweep."""
from importlib import import_module
import sys

import numpy as np

from book import SCENARIOS, execute, matrices
from k12dev import M, attempt, panel, write
from performance import contrast, judge, metrics


def paired(p, rules, groups, cfg):
    """Causal fixed point: daily ceiling depends only on earlier executions."""
    books = {k: execute(p, r, cfg) for k, r in rules.items()}
    for group in groups:
        for _ in range(len(p.days) + 1):
            bound = np.full((len(p.days), M), cfg.reserve)
            for key in group:
                prior = matrices(p, books[key], cfg)['net'].cumsum(0)[:-1]
                bound[1:] = np.minimum(bound[1:], cfg.reserve + prior)
            if rules[group[0]].budget=='pool':
                mask=rules[group[0]].signal[p.first:]
                bound[:]=np.where(mask,bound,cfg.reserve).min(axis=1,keepdims=True)
            if rules[group[0]].budget == 'groups':
                from rules69 import IDS
                bound[:,IDS]=bound[:,IDS].min(1,keepdims=True)
            updates = {k: execute(p, rules[k], cfg, bound) for k in group}
            if all(np.array_equal(books[k], updates[k]) for k in group):
                break
            books.update(updates)
        else:
            raise RuntimeError('no causal convergence')
    return books


def calculate(p, module, dest, number):
    if number >= 67:
        from market import index
        index(p)
    rules = module.rules(p)
    pairs = module.PAIRS
    assert len(pairs) == 3 and [t[0] for t in pairs] == list('ABC')
    summary = {}
    snapshots = {}
    for key, rule in rules.items():
        snapshots[key+'weight'] = np.broadcast_to(rule.weight, rule.signal.shape)[p.first:]
        for field in ('reference', 'shock', 'scale', 'signal', 'accept', 'target', 'anchor'):
            snapshots[key + field] = getattr(rule, field)[p.first:]
    if number == 65:
        snapshots['expected'] = p.forecast[p.first:]
    np.savez_compressed(dest / 'signals.npz', **snapshots, days=p.days.values, rf=p.rf)
    for scenario, cfg in SCENARIOS.items():
        if hasattr(module,'trade') and any(v.budget=='legs' for v in rules.values()):
            books,parts=module.trade(p,rules,cfg)
            np.savez_compressed(dest/(scenario+'_parts.npz'),
                                **{k+str(i):u for k,row in parts.items() for i,u in enumerate(row)})
        elif number in (62,75,95):
            books, changed = module.trade(p, rules, cfg)
        elif number in (60,96,99,109,116):
            books, parts = module.trade(p, rules, cfg)
            np.savez_compressed(dest / (scenario + '_parts.npz'), first=parts[0], second=parts[1])
        else:
            books = paired(p, rules, module.GROUPS, cfg)
        np.savez_compressed(dest / (scenario + '.npz'), **books)
        arms, arrays = {}, {}
        for key, b in books.items():
            arms[key], arrays[key] = metrics(p, rules[key], b, cfg,
                                              parts[key] if rules[key].budget=='legs' else
                                              parts if rules[key].budget=='split' else None)
        if number in (62,75,95):
            for k, mask in changed.items():
                arrays[k]['split'] = mask & (arrays[k]['q'] > 0)
        tests = {a: contrast(p, arrays[a], arrays[b], cfg, offset, scenario == 'base')
                 for a, b, offset in pairs}
        summary[scenario] = dict(arms=arms, tests=tests)
        if number==102:
            summary[scenario]['B_A']=contrast(p,arrays['B'],arrays['A'],cfg,0,False)
        if number>=98 and hasattr(module,'detail2'):
            summary[scenario]['extra']=module.detail2(p,books,arrays,cfg)
        if number==130:
            for k in arms:
                arms[k]['missed_deadline']=sum(summary[scenario]['extra'][k]['late'])
        if number==97:
            for k in 'AB':
                summary[scenario]['C_'+k]=contrast(p,arrays['C'],arrays[k],cfg,0,False)
        if number==95 and scenario=='base':
            summary[scenario]['orientation']=module.distribution(p,books)
        if number==93:
            summary[scenario]['partial']=module.detail(p,books)
            for k,v in [('B','A'),('C','B')]:
                summary[scenario][k+'_'+v]=contrast(p,arrays[k],arrays[v],cfg,0,False)
        if number==92:
            summary[scenario]['transfer']=module.detail(p,arrays)
        if number in (89,134):
            summary[scenario]['balance']=module.balance(p,arrays)
        if number==88:
            summary[scenario]['risk']=module.risk(p,books)
        if number==86:
            summary[scenario]['calendar']=module.calendar(p,arrays)
        if number in (84,85,114,124):
            summary[scenario]['matched']=module.matched(p,rules['D'],books)
        if number==83:
            summary[scenario]['shared']=module.shared(p,arrays,cfg)
        if number == 60:
            summary[scenario]['C_A'] = contrast(p, arrays['C'], arrays['A'], cfg, 0, False)
        if number == 67:
            for a,b in [('A','C'),('S','B')]:
                summary[scenario][a+'_'+b] = contrast(p,arrays[a],arrays[b],cfg,0,False)
        if number in (73,78):
            summary[scenario]['C_A']=contrast(p,arrays['C'],arrays['A'],cfg,0,False)
        if number == 77:
            from collections import Counter
            summary[scenario]['routes']={k:dict(Counter(b['route'].tolist())) for k,b in books.items()}
            summary[scenario]['A_T']=contrast(p,arrays['A'],arrays['T'],cfg,0,False)
        if number == 76:
            summary[scenario]['night'] = module.detail(p,books)
        if number == 72:
            summary[scenario]['paired'] = module.pairs(p,books)
        if number == 71 and scenario == 'base':
            summary[scenario]['market'] = module.attribution(p,books)
        if number == 69:
            summary[scenario]['breadth']=module.examine(p,books,cfg)
        if number == 66:
            summary[scenario]['charges'] = module.cost(p,books,cfg)
        if number == 65 and scenario == 'base':
            summary[scenario]['calendar'] = module.attribution(p,books)
            summary[scenario]['C_B'] = contrast(p,arrays['C'],arrays['B'],cfg,0,False)
        if number == 58:
            summary[scenario]['B_A'] = contrast(p, arrays['B'], arrays['A'], cfg, 0, False)
            assert all(tests[a]['nominal_diff'] == 0 for a in 'ABC')
            assert all(tests[a]['left_only'] == tests[a]['right_only'] == 0 for a in 'AC')
    decision = judge(summary, pairs, number)
    spec = {k: (r.entry, r.end, r.exit, r.budget) for k, r in rules.items()}
    result = dict(number=number, decision=decision, scenarios=summary, pairs=pairs,
                  spec=spec, groups=module.GROUPS)
    write(dest / 'summary.json', result)
    return result


if __name__ == '__main__':
    n, name = int(sys.argv[1]), sys.argv[2]
    module = import_module('rules' + str(n))
    sources = ['CARD58v2.md' if n == 58 else f'CARD{n}.md', 'experiment.py',
               'book.py', 'performance.py', f'rules{n}.py', 'audit.py', 'test_book.py']
    if n==97:
        sources.extend(['rules90.py'])
    if n==96:
        sources.extend(['rules60.py','rules90.py'])
    if n==88:
        sources.extend(['rules68.py','rules72.py'])
    if n==85:
        sources.extend(['rules84.py'])
    if n >= 82:
        sources.extend(['rules81.py','check_more.py'])
    if n >= 79:
        sources.extend(['test_more.py'])
    if n >= 77:
        sources.extend(['limit_order.py'])
    if n == 76:
        sources.extend(['rules65.py'])
    if n in (75,95):
        sources.extend(['rules62.py'])
    if n == 72:
        sources.extend(['CARD72v2.md'])
    if n >= 72:
        sources.extend(['check_later.py','rules69.py','rules59.py'])
    if n == 71:
        sources.extend(['rules59.py','rules70.py'])
    if n >= 67:
        sources.extend(['market.py','check_signals.py'])
    with attempt(name, sources + (['rules59.py'] if n in (63,69) else [])) as output:
        result = calculate(panel(), module, output, n)
        print(result['decision'])
        for key, values in result['scenarios']['base']['tests'].items():
            print(key, values['halves'], values['different'], values['checks'])

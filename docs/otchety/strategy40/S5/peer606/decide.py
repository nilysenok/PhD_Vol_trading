"""Reconstruct the register of 202 decisions from the independent money and sign checks."""
from itertools import product

from .invariants import require, same_keys
from .masks import ident
from .periods import flag, number
from .selection import groups, optional, support_result
from .universe import STAT_KEYS, MAIN, REF, PART, D_KEYS


def expected(amounts, pairs, differences):
    rules = {}
    for stat in STAT_KEYS:
        a,b,part,metric = stat
        rules[a[-1],ident(stat)] = flag(pairs[a,b,part]['pass_'+metric])
    for triple in D_KEYS:
        a,b,part = triple
        d = differences[triple]
        rules[a[-1],f'D:{a}~{b}:{part}'] = (d.values[0]>0 if d.mass else None)
    for (a,b),part in product(REF,PART):
        rules[a[-1],f'{a}:{part}:vs_REF'] = number(pairs[a,b,part]['delta_net'])>0
    for center, prefix, part, cohort, label in product(
            MAIN, ('','E_'), PART, ('day','prompt'), ('net','X')):
        path = prefix+center
        row = amounts[path,part,'DAY' if cohort=='day' else 'prompt']
        amount = number(row['daily_net' if label=='net' else 'daily_xs'])
        rules[center,f'{path}:{part}:{cohort}_{label}'] = amount>0
    require(len(rules)==202,'decision count')
    return rules


def report(d, differences):
    tests, support = d['tests'],d['support']
    groups(support,tests)
    size,lost = support_result(support,'dates','tickers','status')
    votes = expected(d['amounts'],d['pairs'],differences)
    same_keys(tests,votes,'decision keys')
    result = {}
    for center in MAIN:
        subset = {key:value for (a,key),value in votes.items() if a==center}
        missed = [list(k)+[support[k]['dates'],support[k]['tickers']] for k in lost
                  if k[0][-1]==center]
        unstable = [k for k,x in differences.items() if k[0][-1]==center and x.stable is False]
        stage = 'INSUFFICIENT' if missed else (
            'REJECT' if unstable or not all(subset.values()) else 'CONTINUE')
        for k, passed in subset.items():
            row = tests[center,k]
            require(optional(flag,row['passed']) is passed,'decision',center,k,passed,row['passed'])
            require(row['stage']==stage, 'stage',center,k,row['stage'],stage)
        result[center] = dict(passed=sum(v is True for v in subset.values()),
                              stage=stage, lost=missed, unstable=unstable,
                              supported=size[center], failed=[k for k,v in subset.items() if v is False],
                              absent=[k for k,v in subset.items() if v is None])
    return result

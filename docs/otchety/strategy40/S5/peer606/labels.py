"""Lossless translation of two status tokens. Explicit handling of additional pairs."""
from collections import Counter

from .invariants import key_index, require
from .universe import PRIMARY, EXTRA
from .verify_grids import pair_keys

VALUES = {'PASS':'True', 'REJECT':'False'}
INVERSE = {v:k for k,v in VALUES.items()}
FIELDS = ('pass_X','pass_K')


def translate(tables):
    raw = tables['pairs']
    pair_keys(key_index(raw,('a','b','part')))
    changes = Counter()
    updated = []
    for row in raw:
        pair = row['a'],row['b']
        new = row.copy()
        for k in FIELDS:
            token = row[k]
            if pair in PRIMARY:
                require(token in VALUES,pair,k,'primary status',token)
                new[k] = VALUES[token]
            else:
                require(pair in EXTRA and token=='', pair,k,'additional status',token)
            changes[k+'_'+(token or 'absent')]+=1
        updated.append(new)
    require(len(updated)==86 and all(changes[f+'_absent']==24 for f in FIELDS),
            '62 primary and 24 additional pairs')
    output = dict(tables,pairs=updated)
    preserved(tables,output)
    return output, dict(changes)


def preserved(before,after):
    require(set(before)==set(after),'table names')
    for key in before:
        if key!='pairs':
            require(before[key] is after[key],key,'replacement')
    require(len(before['pairs'])==len(after['pairs']),'pair rows')
    for old,row in zip(before['pairs'],after['pairs']):
        copy = row.copy()
        for k in FIELDS:
            copy[k] = INVERSE[copy[k]] if copy[k] else ''
        require(copy==old and old is not row,'pair drift')

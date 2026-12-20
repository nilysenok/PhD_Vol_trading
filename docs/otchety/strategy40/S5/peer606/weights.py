"""Reconcile exposure of each matched side against published cells and exact omissions."""
from math import fsum

from .charges import TERMS
from .invariants import check_strata, natural, require
from .packet import common_effects
from .periods import number
from .selection import optional, check_selection
from .universe import BANDS, STAGES, D_KEYS

FIELDS = (*TERMS, 'gross')


def balance(row, check, key):
    fields = {k:number(row[k]) for k in FIELDS}
    check.close(fsum(fields[k] for k in TERMS[:4]), fields['gross'], (key,'gross'))
    check.close(fields['gross']-fields['fee'], fields['net'], (key,'net'))
    check.close(fields['net']-fields['rf'], fields['xs'], (key,'excess'))


def means(d, triple, side, base, check):
    key = (*triple,side)
    rows = {k:d['means'][(*key,k)] for k in STAGES}
    all_row = d['sensitivity'][(*triple,'all')]
    for stage,row in rows.items():
        raw = 'raw_' if stage=='before' else ''
        for k in ('buys','dates','papers'):
            require(natural(row[k])==natural(all_row[raw+side+'_'+k]),key,stage,k)
        w = natural(row['mass'])
        require(w==(base.mass if stage=='weighted' else natural(row['buys'])),
                key,stage,'weight',w)
        if w:
            balance(row, check, (key,stage))
        else:
            require(all(row[k]=='' for k in FIELDS), key,stage,'missing')
    return rows


def by_stratum(source, weights, triple, results, mass, check):
    """No mean on the unseen side, no synthetic contribution at zero total weight."""
    cells = {}
    for (a,b,part,side,t,band),row in source.items():
        if (a,b,part)!=triple:
            continue
        require(side in BANDS and t in weights, triple, t, side)
        require(natural(row['n'])>0, triple, 'empty stratum')
        cells.setdefault((t,band),{})[side] = row
    cuts = dict.fromkeys(weights, 0)
    split = {side:[] for side in BANDS}
    count = {side:[0,0] for side in BANDS}
    for (ticker,band),sides in cells.items():
        w = min(natural(sides.get(k,{}).get('n',0)) for k in BANDS)
        cuts[ticker] += w
        for side,row in sides.items():
            key = (*triple,ticker,band,side)
            require(natural(row['weight'])==w, key, 'weight')
            x = number(row['mean'])
            y = optional(number,row['contribution'])
            check.optional(y,(x*w/mass if mass else None),(key,'contribution'))
            split[side].append((w,y))
            count[side][0] += natural(row['n'])
            if w:
                count[side][1] += natural(row['n'])
    require(cuts=={t:v[0] for t,v in weights.items()},triple,'17 exact masses')
    for side in BANDS:
        for i,k in enumerate(('before','kept')):
            require(count[side][i]==natural(results[side][k]['buys']),triple,side,k,'buys')
        target = optional(number,results[side]['weighted']['net'])
        check_strata(split[side],mass,target,check,(*triple,side))
    return sum(bool(k) for k in cuts.values())


def evaluation(d, symbols, check):
    bases, contributions, totals = check_selection(d['sensitivity'],symbols,'weight',check)
    effects = {}
    for triple in D_KEYS:
        key = '/'.join(triple)
        base = bases[triple]
        cond = d['matched'][triple]
        require(natural(cond['weight'])==base.mass, triple,'matched mass')
        by_side = {s:means(d,triple,s,base,check) for s in BANDS}
        count = by_stratum(d['strata'], contributions[triple], triple, by_side, base.mass, check)
        stats = dict(mass=base.mass,symbols=count,stable=base.stable,
                     signs=base.signs, value=optional(number,cond['D']))
        effects[key] = stats
        if not base.mass:
            require(all(cond[k]=='' for k in (*FIELDS,'D','m1','m2')),key,'undefined')
            continue
        check.close(stats['value'], base.values[0], (key,'original D'))
        balance(cond,check,key)
        sides = tuple(by_side[k]['weighted'] for k in BANDS)
        for k in FIELDS:
            check.close(number(cond[k]),number(sides[0][k])-number(sides[1][k]),(key,k))
        for name,side in zip(('m1','m2'),sides):
            check.close(number(cond[name]),number(side['net']),(key,name))
        check.close(stats['value'],number(cond['net']), (key,'net and D'))
        changes = [[number(by_side[s][k]['net']) for s in BANDS] for k in STAGES]
        drop, weighting = common_effects(*changes,check,key)
        stats.update(attrition=drop, weight_change=weighting, before=changes[0],
                     kept=changes[1], weighted=changes[2], fee=number(cond['fee']),
                     gross=number(cond['gross']), xs=number(cond['xs']))
    for k,row in d['boundaries'].items():
        triple = k[:3]
        require(triple in bases and k[3] in BANDS and k[4] in STAGES,k)
        bound = d['means'][k[:5]]
        for x in ('dates','buys','papers','mass'):
            require(natural(row[x])<=natural(bound[x]),k,x)
    return bases, effects, dict(totals)

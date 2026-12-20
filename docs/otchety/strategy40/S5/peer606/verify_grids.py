"""Cross-check masks, directional pair tests and signed yearly effects on input dictionaries."""
from decimal import Decimal
from itertools import product

from .invariants import natural, require, same_keys
from .masks import annual, ident, reconstruct
from .periods import number, flag
from .selection import active_axes
from .universe import ALL_PAIRS, EXTRA, PART, RATES, STAT_KEYS, mask_keys


def integer(text):
    value = Decimal(str(text))
    require(value.is_finite() and value == value.to_integral_value(), 'integer', text)
    return int(value)


def integer_fields(row, expected, key):
    for name, value in expected.items():
        require(integer(row[name]) == value, key, name, row[name], value)


def verify_masks(omissions, masks, pairs, syms, count, check):
    active_axes(omissions, syms)
    vectors = annual(omissions)
    same_keys(masks, mask_keys(), 'mask grid')
    family_report = {}
    for grid, length in (('B7',128), ('B4',16)):
        family = reconstruct(vectors, grid)
        raw, peak, holm = family.n, family.nmax, family.holm
        for key in STAT_KEYS:
            metric, path = key[-1], family.paths[key]
            pair = pairs[key[:-1]]
            integer_fields(pair, {metric+'_'+grid+'_n':raw[key],
                                  metric+'_'+grid+'_nmax':peak[key]}, key)
            for m, winner in enumerate(family.leaders):
                full = (*key,grid,m)
                other = family.paths[winner]
                row = masks[full]
                expected = {'L':length, 'U':path.u[m], 'D':path.d,
                            'win_U':other.u[m], 'win_D':other.d,
                            'n':raw[key], 'nmax':peak[key], 'holm':holm[key]}
                integer_fields(row, expected, full)
                require(row['winner']==ident(winner), full, 'winner', row['winner'], winner)
                if path.d:
                    check.close(number(row['T']), path.displayed(m), (full,'T'))
                else:
                    require(row['T']=='', full, 'undefined statistic')
                if count is None:
                    require(row['N']==row['corrected']=='', full, 'unexpected search count')
                else:
                    require(natural(row['N'])==count, full, 'search count')
                    require(natural(row['corrected']) == min(length,count*raw[key]),
                            full, 'search numerator')
        family_report[grid] = {
            'L':length, 'tests':len(raw), 'min_n':min(raw.values()),
            'min_max':min(peak.values()), 'min_holm':min(holm.values()),
            'min_keys':[ident(k) for k,n in raw.items() if n==min(raw.values())],
            'max_key':ident(family.leaders[0]),
            'zero_denominators':sum(not p.d for p in family.paths.values()),
        }
    return family_report


def pair_numbers(row, key, check):
    extra = key[:2] in EXTRA
    tests = {}
    for k in ('X','K','net'):
        change = number(row['delta_'+k])
        direct = number(row[k+'_a'])-number(row[k+'_b'])
        check.close(change/100, direct/100, (key, k))
        if k=='net':
            continue
        if extra:
            fields = ['pass_'+k]+[k+'_'+g+'_'+f for g,f in product(('B4','B7'),('n','nmax'))]
            require(all(row[v]=='' for v in fields), key, 'extra decision')
        else:
            tests[k] = flag(row['pass_'+k])
    return tests


def pair_keys(rows):
    same_keys(rows, ((*p,part) for p,part in product(ALL_PAIRS, PART)), 'pairs')

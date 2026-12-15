"""Registered R16 status rules, no model selection."""
from numeric import Expression as E

ORDER = ('unavailable', 'insufficient_support', 'fail', 'pass')


def worst(values):
    return min(values, key=ORDER.index)


def compare_status(result, reference, external=False, complete=True):
    reasons = []
    if not complete or not result or result['eligible_rows'] == 0:
        return 'unavailable', ['no_eval_or_eligible']
    if external and result['eligible_names'] < 9:
        return 'insufficient_support', ['changed_names']
    for key in ('m17', 'J', 'eligible_gain', 'mse_mu'):
        if result[key].sign() <= 0:
            reasons.append(key)
    if reference['m17'].sign() <= 0:
        reasons.append('no_old_gain')
    if external:
        if result['within'].sign() <= 0:
            reasons.append('within')
        if result['wins'] < 9:
            reasons.append('wins')
    return ('fail', reasons) if reasons else ('pass', [])


def conclude(statuses):
    """statuses[(branch,block,method)] after joint intersection of three menus."""
    out = {}
    for method in ('L', 'R', 'A', 'H'):
        branches = []
        for branch, year, needed in [('E2016', '2016', 3), ('E2018', '2018', 9)]:
            external = statuses[branch, year, method]
            internal = [v for (b, block, r), v in statuses.items()
                        if b == branch and r == method and 'Q' in block]
            support = sum(v in ('fail', 'pass') for v in internal)
            if external in ('unavailable', 'insufficient_support') or support < needed:
                final = 'unavailable'
            elif external != 'pass' or internal.count('pass') < needed:
                final = 'fail'
            else:
                final = 'pass'
            out[branch, method] = final
            branches.append(final)
        out['ALL', method] = worst(branches)
    return out

"""Literal R16 section 20, no ranking or selection of methods/menus."""
ORDER = ('unavailable', 'insufficient_support', 'fail', 'pass')


def menu_status(x, outer):
    if not x['available'] or x['eligible_rows'] == 0:
        return 'unavailable', 'no_eval_or_eligible'
    if outer and x['eligible_names'] < 9:
        return 'insufficient_support', 'changed_names_lt9'
    if not x['old_positive']:
        return 'fail', 'no_old_gain'
    tests = ['D_positive', 'J_positive', 'eligible_positive', 'mse_mu_positive']
    if outer:
        tests += ['within_positive', 'names_ge9']
    bad = [name for name in tests if not x[name]]
    return ('fail', ','.join(bad)) if bad else ('pass', 'all_conditions')


def block_status(statuses):
    return min(statuses, key=ORDER.index)


def branch_status(outer, inner, required):
    supported = sum(x in ('pass', 'fail') for x in inner)
    passed = sum(x == 'pass' for x in inner)
    if outer == 'unavailable' or supported < required:
        return 'unavailable'
    if outer != 'pass' or passed < required:
        return 'fail'
    return 'pass'

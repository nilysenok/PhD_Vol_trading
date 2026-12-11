"""C109 nominal-active day utility on the unchanged isolated financial book."""
import numpy as np
from c107_teacher import unit_excess as canonical_unit_excess


def utility_days(days):
    result = days.copy()
    if not np.isfinite(result[['net', 'eksp']].to_numpy(float)).all():
        raise ValueError('Nonfinite selected nominal financial days')
    active = result.eksp.to_numpy(float) > 0
    wins = (result.net.to_numpy(float) > 0)&active
    result['active'], result['win'] = active, wins
    result['u'] = 2*wins.astype(np.int64)-active.astype(np.int64)
    return result


def unit_excess(raw, global_calendar, annual_rates, entry, exit, *, campaign_id=None):
    result = canonical_unit_excess(raw, global_calendar, annual_rates, entry, exit,
                                   campaign_id=campaign_id)
    result['days'] = utility_days(result['days'])
    result['U'] = sum(int(x) for x in result['days'].u)
    result['U_ticks'] = 1000000*result['U']
    result['namespace'] = 'c109_counterfactual_unit_excess_and_day_utility'
    return result

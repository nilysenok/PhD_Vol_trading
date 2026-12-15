"""Pure clock, representative, measure and accounting definitions."""
from fractions import Fraction
from real import real, log

POLICIES = ('B', 'X', 'Q0', 'D', 'C', 'DC', 'DN', 'U', 'UP', 'UV', 'UC', 'UN',
            'S', 'SM', 'SF', 'SG', 'SN')
MEASURES = ('omega_R', 'nu_R', 'nu_P')
COMPARISONS = {'D': ('B', 'X', 'Q0', 'C', 'DC'),
               'U': ('B', 'X', 'Q0', 'D', 'UP', 'UV', 'UC'),
               'S': ('B', 'X', 'Q0', 'SM', 'SF', 'SG')}


def representative(issued):
    # No label or future-date field is required or inspected.
    selected = {}
    for r in issued:
        key = (r['branch'], r['block'], r['ticker'], r['target_idx'])
        if key not in selected or r['s'] < selected[key]['s']:
            selected[key] = r
    return selected


def masks_weights(R, P):
    if not R or len(R) != len(P) or any(len(row) != 17 for row in R+P):
        raise ValueError('17-name calendar masks')
    if any(p and not r for rr, pp in zip(R, P) for r, p in zip(rr, pp)):
        raise ValueError('positive mask not subset of realized')
    T = len(R)
    omega = [[Fraction(1, 17*T)]*17 for _ in R]
    omega_R = [[w*int(r) for w, r in zip(ww, rr)] for ww, rr in zip(omega, R)]
    def personal(mask):
        n = [sum(row[i] for row in mask) for i in range(17)]
        if any(x == 0 for x in n):
            return None
        return [[Fraction(int(row[i]), 17*n[i]) for i in range(17)] for row in mask]
    return {'omega': omega, 'omega_R': omega_R, 'nu_R': personal(R), 'nu_P': personal(P)}


def qlike(Y, F):
    y, f = real(Y), real(F)
    if y.rational is None or f.rational is None or y.rational < 0 or f.rational <= 0:
        raise ValueError('invalid label or price')
    return None if y.rational == 0 else y/f-log(y/f)-1


def lottery(B, X, Y, pi):
    left, right = qlike(Y, B), qlike(Y, X)
    if left is None:
        return None
    return (1-real(pi))*left+real(pi)*right


def ledger_skeleton():
    rows = []
    blocks = [('E2016', f'2015Q{q}') for q in range(1, 5)]+[('E2016', '2016')]
    blocks += [('E2018', f'{year}Q{q}') for year in range(2015, 2018) for q in range(1, 5)]
    blocks += [('E2018', '2018')]
    for branch, block in blocks:
        for policy in POLICIES:
            rows.append((branch, block, 'absolute', 'nu_P', policy, '', 0, 'not_opened'))
            for measure in MEASURES:
                rows.append((branch, block, 'pair', measure, policy, 'Q0', 0, 'not_opened'))
                if policy not in ('B', 'X', 'Q0'):
                    rows.append((branch, block, 'posthoc', measure, policy, '', 0, 'not_opened'))
        for policy, controls in COMPARISONS.items():
            for control in controls:
                for measure in MEASURES:
                    rows.append((branch, block, 'derived', measure, policy, control, 0, 'not_opened'))
    return rows


def menu(groups, ready):
    out = {'B': [0.]*17, 'X': [1.]*17, 'Q0': [0.5]*17}
    channels = {'D': ('D', 'C', 'DC', 'DN'),
                'U': ('U', 'UP', 'UV', 'UC', 'UN'),
                'S': ('S', 'SM', 'SF', 'SG', 'SN')}
    for channel, rules in channels.items():
        for rule in rules:
            out[rule] = list(groups[rule]) if ready[channel] else [0.5]*17
            if len(out[rule]) != 17 or any(not 0 <= p <= 1 for p in out[rule]):
                raise ValueError('invalid saved probability')
    return out

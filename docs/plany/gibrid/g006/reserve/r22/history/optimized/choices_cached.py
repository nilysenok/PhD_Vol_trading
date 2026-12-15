"""Stage-S menu and numerical witnesses, with no labels or loss functions."""
from fractions import Fraction
from real import real, g, log
from model import personal_scores, market_scores
from projection_cached import certify, geometry
from protocol import menu
from s_digest import expressions, certificate


def rotated(values):
    # R22_M1_ROTATION: z'_i=z_(i-1 mod17), before the active restriction.
    return values[-1:]+values[:-1]


def choices(names, snapshots, errors, signals, coarse, loads, prefix=None):
    B = [snapshots[n]['B'] for n in names]
    X = [snapshots[n]['X'] for n in names]
    mu = [snapshots[n]['mu_old'] for n in names]
    ready_basic = all(coarse[n]['ready'] and len(errors[n]) == 22 for n in names)
    ready = {'D': ready_basic, 'U': ready_basic, 'S': False}
    reports, values, witnesses = {}, {}, []
    scores = {}
    if ready_basic:
        p = [personal_scores(errors[n]) for n in names]
        for rule in ('D', 'U', 'UP', 'UV'):
            scores[rule] = [row[rule] for row in p]
        scores['C'] = [(1+g((1/real(b)-1/real(x))*real(m)+log(real(b)/real(x))))/2
                       for b, x, m in zip(B, X, mu)]
        scores['DC'], scores['UC'] = rotated(scores['D']), rotated(scores['U'])
    market = market_scores(B, X, [signals[n] for n in names], [loads[n] for n in names])
    ready['S'] = ready_basic and market['ready']
    if ready['S']:
        for rule in ('S', 'SM', 'SF', 'SG'):
            scores[rule] = market[rule]
    for rule, score in scores.items():
        report = certify(B, X, mu, score, frozen_cache=None if prefix is None else prefix.intervals)
        reports[rule] = report
        values[rule] = report['pi']
        if rule in ('D', 'U', 'S'):
            values[{'D': 'DN', 'U': 'UN', 'S': 'SN'}[rule]] = report['pi_N']
        witnesses.append({'rule': rule, 'rank': report['rank'], 'digits': report['digits'],
                          'score_sha256': expressions(score) if prefix is None else prefix.digest(score),
                          'certificate_sha256': certificate(report),
                          'recipe': 'recompute from same frozen prefix and certified mu_old; no Y of this query'})
    probabilities = menu(values, ready)
    geo = geometry(reports['D'], reports['U']) if ready_basic else {
        'cosine': None, 'reason': 'public_not_ready', 'zero_D': 17, 'zero_U': 17}
    return probabilities, ready, witnesses, geo

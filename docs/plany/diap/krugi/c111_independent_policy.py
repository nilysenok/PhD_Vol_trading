"""Independent exact E/Q/R expectations and decisions; no author imports."""
from dataclasses import dataclass
from fractions import Fraction
from c111_independent_models import DataError, integer


@dataclass(frozen=True)
class Scores:
    r: Fraction
    tau: Fraction
    J: Fraction
    q: Fraction
    R: Fraction
    D: Fraction
    theta: Fraction
    goal: Fraction


def ratio(w, a):
    return Fraction(w, a) if a else Fraction(0)


def score(prediction, wi, ai, strategy):
    integer(wi, 0)
    integer(ai, 0)
    if wi > ai or strategy not in ('S5', 'S6'):
        raise DataError('Invalid actual counts/strategy')
    r = ratio(wi, ai)
    p = Fraction(289 if strategy == 'S5' else 307, 500)
    tau = min(r, p)
    j = chance = campaign = post = mass = Fraction(0)
    seen = set()
    for w, a, probability in prediction.states:
        integer(w, 0)
        integer(a, 0)
        if w > a or (w, a) in seen or type(probability) is not Fraction or probability < 0:
            raise DataError('Invalid fitted probability law')
        seen.add((w, a))
        surplus = w-tau*a
        if ai+a:
            j += probability*surplus/(ai+a)
            if surplus > 0:
                chance += probability
        campaign += probability*ratio(w, a)
        post += probability*ratio(wi+w, ai+a)
        mass += probability
    if mass != 1 or type(prediction.excess) is not Fraction:
        raise DataError('Unnormalised law/nonrational RETURN')
    return Scores(r, tau, j, chance, campaign, post-r, prediction.excess, p)


def admit(scores, policy, valid=True, guards=True):
    if policy not in ('E', 'Q', 'R', 'RETURN', 'B0MATCH'):
        raise DataError('Unknown policy')
    if type(valid) is not bool or type(guards) is not bool:
        raise DataError('Exact validity/guards required')
    if not valid or not guards:
        return False
    if not isinstance(scores, Scores):
        raise DataError('Scores required for a valid learned policy')
    if policy == 'B0MATCH':
        return True
    if scores.theta <= 150000:
        return False
    if policy == 'RETURN':
        return True
    if policy == 'E':
        return scores.J > 0
    if policy == 'Q':
        return scores.q > Fraction(1, 2)
    return scores.R > scores.goal

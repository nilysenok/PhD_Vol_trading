"""Exact E/Q/R admission only; no source, positions, execution or money book."""

from dataclasses import dataclass
from fractions import Fraction

from c111_models import Prediction
from c111_values import (DataError, counts, decode_fraction, encode_fraction,
                         exact_keys, ratio, strategy_name)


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


def _validate_prediction(prediction):
    if type(prediction) is not Prediction or type(prediction.theta) is not Fraction:
        raise DataError("exact Prediction required")
    seen, mass = set(), Fraction(0)
    if type(prediction.joint) is not tuple or not prediction.joint:
        raise DataError("joint law must be nonempty immutable tuple")
    for w, a, p in prediction.joint:
        counts(w, a)
        if (w, a) in seen or type(p) is not Fraction or p < 0:
            raise DataError("invalid joint state/mass")
        seen.add((w, a))
        mass += p
    if mass != 1:
        raise DataError("joint mass must sum to1")


def score(prediction, wi, ai, strategy):
    _validate_prediction(prediction)
    r = ratio(wi, ai)
    p = Fraction(289 if strategy_name(strategy) == "S5" else 307, 500)
    tau = min(r, p)
    j, q, campaign, post = (Fraction(0) for _ in range(4))
    for w, a, mass in prediction.joint:
        surplus = w - tau * a
        if ai + a > 0:
            j += mass * surplus / (ai + a)
            if surplus > 0:
                q += mass
        campaign += mass * ratio(w, a)
        post += mass * ratio(wi + w, ai + a)
    return Scores(r, tau, j, q, campaign, post - r, prediction.theta, p)


def admit(scores, policy, valid=True, guards=True):
    if policy not in ("E", "Q", "R", "RETURN", "B0MATCH"):
        raise DataError("unknown policy")
    if type(valid) is not bool or type(guards) is not bool:
        raise DataError("valid/guards must be bool")
    if not valid or not guards:
        return False
    _validate_scores(scores)
    if policy == "B0MATCH":
        return True
    if scores.theta <= 150000:
        return False
    return {"E": scores.J > 0, "Q": scores.q > Fraction(1, 2),
            "R": scores.R > scores.goal, "RETURN": True}[policy]


def _validate_scores(scores):
    if type(scores) is not Scores:
        raise DataError("Scores required for a VALID decision")
    if any(type(x) is not Fraction for x in scores.__dict__.values()):
        raise DataError("scores must be exact fractions")
    if scores.goal not in (Fraction(289, 500), Fraction(307, 500)):
        raise DataError("goal must be fixed S5/S6 target")
    if not 0 <= scores.r <= 1 or scores.tau != min(scores.r, scores.goal):
        raise DataError("invalid ratio/tau/goal binding")
    if not 0 <= scores.q <= 1 or not 0 <= scores.R <= 1:
        raise DataError("invalid chance/campaign ratio")
    if not -scores.tau <= scores.J <= 1 - scores.tau:
        raise DataError("J outside possible surplus range")
    if not -scores.r <= scores.D <= 1 - scores.r:
        raise DataError("D outside possible prefix-gain range")
    if not 0 <= scores.J - scores.D <= scores.r - scores.tau:
        raise DataError("invalid J/D/ratio/tau identity")


def encode_scores(scores):
    _validate_scores(scores)
    return {name: encode_fraction(value) for name, value in scores.__dict__.items()}


def decode_scores(value):
    names = ("r", "tau", "J", "q", "R", "D", "theta", "goal")
    exact_keys(value, names)
    result = Scores(**{name: decode_fraction(value[name]) for name in names})
    _validate_scores(result)
    return result

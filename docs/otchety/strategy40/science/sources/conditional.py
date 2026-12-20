"""Diagnostic paired forecasts on a supplied panel. No readers, tuning or strategy code."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from math import fsum, isfinite
from numbers import Real
from typing import Optional

import numpy as np


# One clock for the fictitious panel. An overnight exit does not change the order date.
CLOCK = timezone(timedelta(hours=3))
TOL = 1e-10
BASE, RAW, DELTA = "X", "X+Z", "X+(Z|X)"
QUAD, QDELTA = "Q(X)", "Q(X)+(Z|Q(X))"


@dataclass(frozen=True)
class Opportunity:
    symbol: str
    x: tuple
    z: tuple
    x_at: datetime
    z_at: datetime
    quote_at: datetime
    order: datetime
    fill: Optional[datetime]
    exit: Optional[datetime]
    known: datetime
    gross: float
    quote: float
    fee: float

    @property
    def day(self):
        return self.order.astimezone(CLOCK).date()


@dataclass(frozen=True)
class Action:
    forecast: float
    order: bool
    filled: bool
    gross: float
    fee: float

    @property
    def net(self):
        return self.gross - self.fee


def _number(v):
    return isinstance(v, Real) and not isinstance(v, bool) and isfinite(v)


def _validate(rows):
    if not rows:
        raise ValueError("empty panel")
    seen, shapes = set(), set()
    for r in rows:
        if not isinstance(r.symbol, str) or not r.symbol or r.symbol.strip() != r.symbol:
            raise ValueError("symbol")
        if not all(isinstance(a, tuple) and a and all(map(_number, a)) for a in (r.x, r.z)):
            raise ValueError("finite nonempty feature tuples required")
        shapes.add((len(r.x), len(r.z)))
        if not all(map(_number, (r.gross, r.quote, r.fee))) or min(r.quote, r.fee) < 0:
            raise ValueError("invalid outcome or cost")
        stamps = (r.x_at, r.z_at, r.quote_at, r.order, r.known)
        if r.fill is not None or r.exit is not None:
            stamps += (r.fill, r.exit)
        elif r.gross != 0 or r.fee != 0:
            raise ValueError("unfilled opportunity must settle at zero")
        if not all(isinstance(t, datetime) and t.utcoffset() is not None for t in stamps):
            raise ValueError("need complete timezone-aware timestamps")
        x, z, quote, order, known, *trade = (t.astimezone(CLOCK) for t in stamps)
        if max(x, z, quote) >= order or known <= order:
            raise ValueError("information arrived too late or outcome too early")
        if trade and not order < trade[0] < trade[1] <= known:
            raise ValueError("invalid fill, exit or outcome time")
        if (order, r.symbol) in seen:
            raise ValueError("duplicate opportunity")
        seen.add((order, r.symbol))
    if len(shapes) > 1:
        raise ValueError("inconsistent features")


def _standard(train, test):
    # Drop a column constant in training even if it changes in the forecast panel.
    keep = np.ptp(train, axis=0) > 0
    a, b = train[:, keep], test[:, keep]
    shift, scale = a.mean(axis=0), a.std(axis=0)
    return (a-shift)/scale, (b-shift)/scale


def _product(a, b):
    # Avoid backend-dependent floating-point status flags of accelerated matmul.
    return np.einsum("ij,j->i" if b.ndim == 1 else "ij,jk->ik", a, b)


def _ridge(a, b, y, penalty):
    # Intercept unpenalized. The objective uses mean squared error, not its sum.
    mu = y.mean()
    coef = np.linalg.solve(_product(a.T, a) / len(y) + penalty*np.eye(a.shape[1]),
                           _product(a.T, y-mu) / len(y))
    return mu + _product(a, coef), mu + _product(b, coef)


def _innovation(a, b, z, u):
    # Project onto the past X span without shrinkage. Exact copies carry no novelty.
    design = np.column_stack((np.ones(len(a)), a))
    test = np.column_stack((np.ones(len(b)), b))
    coef = np.linalg.lstsq(design, z, rcond=None)[0]
    past, future = z-_product(design, coef), u-_product(test, coef)
    keep = past.std(axis=0) > TOL
    v, w = _standard(past[:, keep], future[:, keep])
    if np.any(np.abs(_product(design.T, v) / len(a)) > 1e-7):
        raise ArithmeticError("unstable projection")
    return v, w


def _features(rows, name):
    return np.array([getattr(r, name) for r in rows], dtype=float)


def _quadratic(a):
    i, j = np.triu_indices(a.shape[1])
    return np.column_stack((a, a[:, i]*a[:, j]))


def _predict(train, test, penalty, quadratic):
    # Only the training labels enter this function. Same X benchmark for both additions.
    y = _features(train, "gross")
    x, xt = _standard(_features(train, "x"), _features(test, "x"))
    z, zt = _standard(_features(train, "z"), _features(test, "z"))
    models, counts = {}, {}

    def pair(base, extra, a, b):
        fitted, models[base] = _ridge(a, b, y, penalty)
        v, w = _innovation(a, b, z, zt)
        counts[base], counts[extra] = a.shape[1], v.shape[1]
        models[extra] = models[base].copy()
        if v.shape[1]:
            models[extra] += _ridge(v, w, y-fitted, penalty)[1]

    pair(BASE, DELTA, x, xt)
    models[RAW] = _ridge(np.column_stack((x, z)), np.column_stack((xt, zt)), y, penalty)[1]
    counts[RAW] = x.shape[1]+z.shape[1]
    if quadratic:
        pair(QUAD, QDELTA, *_standard(_quadratic(x), _quadratic(xt)))
    if not all(np.isfinite(v).all() for v in models.values()):
        raise ArithmeticError("nonfinite prediction")
    return models, counts


def _score(r, forecast):
    order = forecast > r.quote
    filled = order and r.fill is not None
    return Action(forecast, order, filled, r.gross if filled else 0., r.fee if filled else 0.)


def _metrics(scored, candidate, reference):
    rows = [(r, actions[candidate], actions[reference]) for r, actions in scored]
    n = len(rows)
    daily = defaultdict(lambda: [[], []])
    for r, a, b in rows:
        daily[r.day][0].append(a.net)
        daily[r.day][1].append(b.net)
    delta = fsum(a.net-b.net for _, a, b in rows)
    return dict(
        n=n, days=len(daily),
        base_mse=fsum((b.forecast-r.gross)**2 for r, a, b in rows)/n,
        new_mse=fsum((a.forecast-r.gross)**2 for r, a, b in rows)/n,
        base_net=fsum(b.net for _, _, b in rows),
        new_net=fsum(a.net for _, a, _ in rows),
        gross_delta=fsum(a.gross-b.gross for _, a, b in rows),
        fee_delta=fsum(a.fee-b.fee for _, a, b in rows),
        net_delta=delta, mean_delta=delta/n,
        orders_changed=sum(a.order != b.order for _, a, b in rows),
        fills_changed=sum(a.filled != b.filled for _, a, b in rows),
        both=sum(a.filled and b.filled for _, a, b in rows),
        added=sum(a.filled and not b.filled for _, a, b in rows),
        dropped=sum(b.filled and not a.filled for _, a, b in rows),
        added_net=fsum(a.net for _, a, b in rows if not b.filled),
        dropped_net=fsum(b.net for _, a, b in rows if not a.filled),
        joint_losses=sum(a.net < 0 and b.net < 0 for _, a, b in rows),
        joint_loss_amount=fsum(-a.net for _, a, b in rows if a.net < 0 and b.net < 0),
        joint_loss_days=sum(fsum(u) < 0 and fsum(v) < 0 for u, v in daily.values()),
    )


def _summary(scored, candidate, reference):
    def group(key):
        groups = defaultdict(list)
        for r, actions in scored:
            groups[key(r)].append((r, actions))
        return {k: _metrics(v, candidate, reference) for k, v in sorted(groups.items())}

    return dict(total=_metrics(scored, candidate, reference),
                year=group(lambda r: r.day.year), symbol=group(lambda r: r.symbol),
                day=group(lambda r: r.day))


def evaluate(panel, *, penalty, quadratic=False):
    """Expand daily using only fully settled earlier dates. No best-model selection."""
    if not _number(penalty) or penalty <= 0 or type(quadratic) is not bool:
        raise ValueError("fixed positive ridge penalty and explicit boolean required")
    rows = tuple(panel)
    _validate(rows)
    by_day = defaultdict(list)
    for r in sorted(rows, key=lambda x: (x.order.astimezone(CLOCK), x.symbol)):
        by_day[r.day].append(r)
    settled = {d: max(r.known.astimezone(CLOCK) for r in group) for d, group in by_day.items()}
    models, pairs = [BASE, RAW, DELTA], [(DELTA, BASE), (RAW, BASE), (DELTA, RAW)]
    if quadratic:
        models += [QUAD, QDELTA]
        pairs += [(QUAD, BASE), (QDELTA, QUAD), (QDELTA, BASE)]
    folds, scored = [], []
    for day, test in by_day.items():
        cutoff = datetime.combine(day, time.min, tzinfo=CLOCK)
        eligible = tuple(d for d in by_day if d < day and settled[d] < cutoff)
        train = [r for d in eligible for r in by_day[d]]
        audit = dict(day=day, cutoff=cutoff, train_days=eligible, n_train=len(train),
                     purged=tuple(d for d in by_day if d < day and settled[d] >= cutoff),
                     n_test=len(test), skipped=not train)
        folds.append(audit)
        if not train:
            continue
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            pred, audit["columns"] = _predict(train, test, float(penalty), quadratic)
        for i, r in enumerate(test):
            scored.append((r, {name: _score(r, float(pred[name][i])) for name in models}))
    if not scored:
        raise ValueError("no date with eligible training history")
    return dict(penalty=float(penalty), models=tuple(models), pairs=tuple(pairs),
                folds=tuple(folds), scored=tuple(scored),
                comparisons={p: _summary(scored, *p) for p in pairs})

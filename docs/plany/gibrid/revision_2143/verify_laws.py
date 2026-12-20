"""Independent DEV mechanisms 2147–2153. No access to archives or test labels."""

import numpy as np
from scipy.optimize import root


def _describe(b, x, h):
    """Anchor, common state and permutation from rank to name on each morning."""
    l, w, m = np.moveaxis(x[:, :, 1:4], -1, 0)
    anchor = b * np.exp((5*l/(5+h) + 22*w/(22+h) + 66*m/(66+h)) / 3)
    order = np.argsort(np.round(w+m, decimals=10), axis=1, kind="stable")
    z = x[:, :, 7:10].sum(axis=2)
    common = [np.tanh(col).mean(axis=1) for col in (l, w, m, np.log(b/.0004))]
    extended = [(z > 0).mean(axis=1), np.tanh(z).mean(axis=1),
                np.tanh(x[:, :, 7]).mean(axis=1)]
    return anchor, np.column_stack(common + extended), order


def _balance(donors, requests):
    """Solve the strictly monotone moment equations with Powell's hybrid method."""
    n, d = donors.shape
    if n == 1:
        return np.ones((len(requests), 1))
    center = donors.mean(axis=0)
    z = np.ascontiguousarray(donors - center)
    ridge = np.eye(d) / 22
    # Linearization at uniform weights gives an initial point for MINPACK.
    initial = np.linalg.solve(np.dot(z.T, z)/n + ridge, (requests - center).T).T

    def probability(theta):
        logp = np.dot(z, theta)
        p = np.exp(logp - logp.max())
        return p / p.sum()

    def residual(theta, target):
        return np.dot(probability(theta), z) + theta/22 - target

    def jacobian(theta, target):
        p = probability(theta)
        deviations = z - np.dot(p, z)
        return np.dot(deviations.T, p[:, None] * deviations) + ridge

    weights = np.empty((len(requests), n))
    for row, target in enumerate(requests - center):
        ans = root(residual, initial[row], args=(target,), jac=jacobian, method="hybr",
                   options={"xtol": 1e-12, "factor": 1.})
        # A small MINPACK step does not by itself establish the moment equation.
        if np.max(np.abs(ans.fun)) > 2e-14:
            ans = root(residual, np.zeros(d), args=(target,), jac=jacobian, method="lm",
                       options={"ftol": 1e-14, "xtol": 1e-14, "gtol": 1e-14})
        p = probability(ans.x)
        error = np.dot(p, donors) - requests[row] + ans.x / 22
        if not (np.max(np.abs(error)) < 1e-13 and abs(p.sum()-1) < 1e-14 and (p > 0).all()):
            raise ArithmeticError("donor weights failed the dual residual or simplex check")
        weights[row] = p
    return weights


def _reliable(weights):
    """Compare probability masses of contiguous groups from the latest date back."""
    n = weights.shape[1]
    starts = np.arange(0, n, 22)
    uniform = np.minimum(22, n - starts) / n
    grouped = np.add.reduceat(weights[:, ::-1], starts, axis=1)
    concentration = np.sum((grouped - uniform)**2 / uniform, axis=1, keepdims=True)
    return 1/n + (weights - 1/n) / np.sqrt(1 + concentration)


def predict(train, test, h):
    """Return seven arrays of positive forecasts in the order 2147 through 2153."""
    if h not in (1, 5, 22):
        raise ValueError("invalid horizon")
    train_b, train_x, labels, _ = train
    anchor, requests, current_order = _describe(*test, h)
    rank = np.argsort(current_order, axis=1)
    y = labels[:, :, h-1]
    days = (y > 0).any(axis=1)
    if not days.any() or not len(anchor):
        return np.broadcast_to(anchor, (7, *anchor.shape)).copy()
    b, states, order = _describe(train_b[days], train_x[days], h)
    y = y[days]
    mask = y > 0
    r = np.divide(y, b, out=np.zeros_like(b), where=mask)
    c = _balance(states[:, :4], requests[:, :4])
    e = _balance(states, requests)
    n = len(b)
    uniform = np.full((1, n), 1/n)

    # Store separate sums on historical names and on historical ranks.
    # A missing answer is excluded through its own probability denominator.
    cells = np.stack((mask, np.minimum(r, 2.), np.maximum(r-2., 0.)), axis=2)
    sorted_cells = np.take_along_axis(cells, order[:, :, None], axis=1)
    packed = np.concatenate((cells, sorted_cells), axis=1).reshape(n, -1)

    def parts(weight, personal=False):
        totals = np.dot(weight, packed).reshape(len(weight), 34, 3)
        own = totals[:, :17]
        if not personal:
            matched = np.take_along_axis(totals[:, 17:], rank[:, :, None], axis=1)
            own = (own + matched) / 2
        mass, body, tail = np.moveaxis(own, -1, 0)
        return (np.divide(body, mass, out=np.ones_like(body), where=mass > 0),
                np.divide(tail, mass, out=np.zeros_like(tail), where=mass > 0))

    c_safe, e_safe = _reliable(c), _reliable(e)
    common, excess = parts(c_safe), parts(e_safe)
    flat = parts(uniform)
    estimates = np.stack((common[0] + excess[1],
                          flat[0] + excess[1],
                          parts(c_safe, True)[0] + parts(e_safe, True)[1],
                          common[0] + flat[1],
                          parts(c)[0] + parts(e)[1],
                          common[0] + common[1],
                          excess[0] + excess[1]))
    return estimates * anchor


def _check():
    rng = np.random.default_rng(2147)

    def sample(n):
        b = rng.lognormal(-8, .4, (n, 17))
        x = rng.normal(0, .4, (n, 17, 47))
        x[:, :, 7:10] = 0.
        for day in range(n):
            x[day, day % 17, 7+day % 3] = 1.
        x[:, 1, 2:4] = x[:, 0, 2:4]
        x[:, 2, 2:4] = x[:, 0, 2:4] + 1e-13
        return b, x

    def describe(data, h):
        b, x = data
        attenuation = 1 / (1 + h / np.array([5., 22., 66.]))
        a = b * np.exp(np.mean(x[:, :, 1:4] * attenuation, axis=2))
        features = []
        order = []
        for level, row in zip(b, x):
            z = row[:, 7:10].sum(axis=1)
            features.append([*np.tanh(row[:, 1:4]).mean(axis=0),
                             np.tanh(np.log(level/.0004)).mean(), (z > 0).mean(),
                             np.tanh(z).mean(), np.tanh(row[:, 7]).mean()])
            keys = np.round(row[:, 2] + row[:, 3], 10)
            order.append(sorted(range(17), key=lambda i: (keys[i], i)))
        return a, np.array(features), np.array(order)

    def reliable(p):
        group = np.arange(len(p)-1, -1, -1) // 22
        q = np.full(len(p), 1 / len(p))
        expected = np.bincount(group, weights=q)

        def concentration(values):
            actual = np.bincount(group, weights=values)
            return np.sum((actual - expected)**2 / expected)

        v = concentration(p)
        alpha = (1 + v)**-.5
        safe = alpha*p + (1-alpha)*q
        np.testing.assert_allclose(concentration(safe), v/(1+v), atol=1e-13)
        return safe

    past, present = sample(54), sample(6)
    labels = rng.lognormal(-8, 1.1, (54, 17, 22))
    labels[rng.random(size=labels.shape) < .3] = 0.
    labels[::11] = 0.
    labels[:, 5] = 0.
    worst = 0.
    for h in (1, 5, 22):
        current, request, position = describe(present, h)
        a, history, order = describe(past, h)
        y = labels[:, :, h-1]
        use = (y > 0).any(axis=1)
        history, order = history[use], order[use]
        ratios = y[use] / a[use]
        n = len(order)
        expected = np.empty((7, *current.shape))
        for t, target in enumerate(request):
            raw = []
            for d in (4, 7):
                z = history[:, :d]
                p = _balance(z, target[None, :d])[0]
                # Eliminate theta using stationarity. Verify its implied simplex.
                theta = 22 * (target[:d] - np.sum(p[:, None]*z, axis=0))
                unscaled = np.exp(np.sum(z*theta, axis=1))
                np.testing.assert_allclose(p, unscaled/unscaled.sum(), rtol=1e-11, atol=0)
                raw.append(p)
            c, e = map(reliable, raw)
            flat = np.full(n, 1/n)
            for rank, name in enumerate(position[t]):
                own = ratios[:, name]
                peer = ratios[np.arange(n), order[:, rank]]
                both = np.stack((own, peer))

                def value(low, high, donor=True):
                    observed = both if donor else own[None]
                    mask = observed > 0
                    if not mask.any():
                        return current[t, name]
                    body = np.minimum(observed, 2)
                    extra = np.maximum(0, observed - 2)
                    first = (body*low).sum() / (mask*low).sum()
                    second = (extra*high).sum() / (mask*high).sum()
                    return current[t, name] * (first + second)

                def direct(p):
                    mass = ((both > 0)*p).sum()
                    return current[t, name] * ((both*p).sum()/mass if mass else 1.)

                expected[:, t, name] = (value(c, e), value(flat, e), value(c, e, False),
                                        value(c, flat), value(*raw), direct(c), direct(e))
        result = predict((*past, labels, None), present, h)
        worst = max(worst, np.max(np.abs(result/expected - 1)))
        np.testing.assert_allclose(result, expected, rtol=1e-11, atol=0)
        cold = predict((*past, np.zeros_like(labels), None), present, h)
        np.testing.assert_allclose(cold, np.broadcast_to(current, cold.shape), rtol=1e-14)
        singleton = np.zeros_like(labels)
        singleton[3, :, h-1] = 3*a[3]
        only = predict((*past, singleton, None), present, h)
        np.testing.assert_allclose(only, 3*np.broadcast_to(current, only.shape), rtol=1e-14)
    print(f"PASS 7 procedures x 3 horizons, simplex, reliability, ranks, masks, "
          f"cold and single donor, max relative forecast error {worst:.3g}")


if __name__ == "__main__":
    _check()

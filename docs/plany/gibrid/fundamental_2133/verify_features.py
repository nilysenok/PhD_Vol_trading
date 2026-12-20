"""Independent early features for the joint 22-session model."""

import numpy as np
import pandas as pd


def extra(frame, days, name):
    """Share of distinct squared-return products separated by 1 to 3 grid slots."""
    calendar = np.asarray(days, dtype="datetime64[D]")
    stamps = pd.DatetimeIndex(frame["timestamp"])
    if stamps.tz is not None:
        stamps = stamps.tz_convert("Europe/Moscow").tz_localize(None)
    if calendar.ndim != 1 or stamps.hasnans or not stamps.is_unique:
        raise ValueError("expected a day vector and unique local quote times")
    offsets = np.arange(600, 1101, 10).astype("timedelta64[m]")
    grid = calendar[:, None] + offsets
    index = stamps.get_indexer(pd.DatetimeIndex(grid.ravel())).reshape(grid.shape)
    prices = np.zeros(grid.shape)
    present = index >= 0
    prices[present] = frame["close"].to_numpy(dtype=float)[index[present]]
    good = present & np.isfinite(prices) & (prices > 0)
    pairs = good[:, :-1] & good[:, 1:]
    ratios = np.divide(prices[:, 1:], prices[:, :-1], out=np.ones(pairs.shape), where=pairs)
    energy = np.log(ratios)**2
    near, far = np.zeros((2, len(calendar)))
    # Each product appears exactly once at its actual grid separation.
    for lag in range(1, 50):
        destination = near if lag <= 3 else far
        destination += np.einsum("ij,ij->i", energy[:, :-lag], energy[:, lag:])
    eligible = (pairs.sum(axis=1) >= 10) & (near + far > 0)
    if name == "IRAO":
        eligible &= calendar != np.datetime64("2015-01-20")
    return np.divide(near, near + far, out=np.zeros_like(near), where=eligible)


def _positive_mean(x):
    count = (x > 0).sum(axis=1)
    return np.divide(x.sum(axis=1), count, out=np.zeros(len(x)), where=count > 0)


def make(histories, s):
    """Build B and the 47 columns strictly from each name's last 66 sessions."""
    mornings = np.asarray(s, dtype="datetime64[D]")
    if len(histories) != 17 or mornings.ndim != 1 or np.isnat(mornings).any():
        raise ValueError("expected 17 histories and a vector of valid morning dates")
    base = np.empty((len(mornings), 17))
    features = np.zeros((len(mornings), 17, 47))
    features[:, :, 0] = 1.
    for i, (dates, rv, signal) in enumerate(histories):
        dates = np.asarray(dates, dtype="datetime64[D]")
        rv, signal = np.asarray(rv, float), np.asarray(signal, float)
        if dates.ndim != 1 or dates.shape != rv.shape or rv.shape != signal.shape:
            raise ValueError(f"name {i} has inconsistent history arrays")
        if np.isnat(dates).any() or (dates[1:] <= dates[:-1]).any():
            raise ValueError(f"name {i} needs a strictly increasing calendar")
        stop = np.searchsorted(dates, mornings, side="left")
        if (stop < 66).any():
            raise ValueError(f"name {i} has fewer than 66 earlier sessions")
        window = rv[stop[:, None] - np.arange(66, 0, -1)]
        window = np.where(np.isfinite(window) & (window > 0), window, 0.)
        average = _positive_mean(window)
        base[:, i] = np.where(average > 0, average, .0004)
        for column, length in enumerate((1, 5, 22), start=1):
            recent = _positive_mean(window[:, -length:])
            np.log(recent / base[:, i], out=features[:, i, column], where=recent > 0)
        # Test each candidate event against its own 22 earlier positions.
        ratios = np.zeros((len(mornings), 3))
        for j, k in enumerate((65, 64, 63)):
            before = _positive_mean(window[:, k-22:k])
            np.divide(window[:, k], before, out=ratios[:, j], where=before > 0)
        event = ratios > 2 + 1e-10
        age = np.logical_and.accumulate(event, axis=1).sum(axis=1)
        amplitude = np.log(ratios[:, 0] / 2, out=np.zeros(len(age)), where=age > 0)
        features[:, i, 7:10] = amplitude[:, None] * (age[:, None] == [1, 2, 3])
        features[:, i, 11+i] = 1.
        features[:, i, 28+i] = features[:, i, 1]
        features[:, i, 45] = signal[stop - 1]
    others = ~np.eye(17, dtype=bool)
    features[:, :, 4:7] = np.einsum("tjc,ij->tic", features[:, :, 1:4], others) / 16
    for source, target in ((7, 10), (45, 46)):
        features[:, :, target] = np.einsum("tj,ij->ti", features[:, :, source], others) / 16
    return base, features


def _check_extra():
    rng = np.random.default_rng(2133)
    days = np.datetime64("2015-01-19") + np.arange(10)
    rows = []
    expected = []
    for i, day in enumerate(days):
        prices = np.exp(rng.normal(0, .1, 51))
        if i == 2:
            prices[10:] = np.nan  # nine observed returns
        if i == 3:
            prices[11:] = np.nan  # ten observed returns
        if i == 4:
            prices[:] = 1.
            prices[-1] = 2.
        if i == 5:
            prices[[2, 4, 20, 33]] = np.nan
            prices[40] = 0.
        if i == 6:
            prices[:] = 1.
            prices[1:] = 2.
            prices[4:] = 2. + 1e-12
        if i == 7:
            prices[:] = np.nan
        if i == 8:
            prices[:] = 1.
            prices[1:5] = 2.  # separation four with zero changes in between
        for k, price in enumerate(prices):
            if np.isfinite(price):
                rows.append((pd.Timestamp(day) + pd.Timedelta(minutes=600+10*k), price))
        rows.append((pd.Timestamp(day) + pd.Timedelta(minutes=1110), 1e8))
        energy = {k: np.log(prices[k] / prices[k-1])**2 for k in range(1, 51)
                  if prices[k] > 0 and prices[k-1] > 0}
        products = [(l-k, a*b) for k, a in energy.items() for l, b in energy.items() if k < l]
        denom = sum(v for _, v in products)
        numerator = sum(v for distance, v in products if distance <= 3)
        expected.append(numerator / denom if len(energy) >= 10 and denom else 0.)
    frame = pd.DataFrame(rows, columns=["timestamp", "close"])
    np.testing.assert_allclose(extra(frame, days, "SBER"), expected, rtol=1e-13)
    assert expected[2] == 0 and expected[3] > 0 and expected[6] == 1 and expected[8] == 0
    expected[1] = 0.
    frame["timestamp"] = frame.timestamp.dt.tz_localize("Europe/Moscow").dt.tz_convert("UTC")
    np.testing.assert_allclose(extra(frame, days, "IRAO"), expected, rtol=1e-13)


def _check_make():
    rng = np.random.default_rng(2133)
    days = np.datetime64("2014-06-09") + np.arange(151)
    s = days[[100, 103, 113, 120, 132]]
    histories = []
    for i in range(17):
        personal = days[rng.random(len(days)) > .1]
        rv = rng.lognormal(-8, .75, size=len(personal))
        rv[rng.random(len(rv)) < .1] = 0.
        if i < 7:
            rv[:] = 1.
            k = np.count_nonzero(personal < s[0])
            if i == 0:
                rv[:k] = 0.
            elif i <= 3:
                rv[k-i:k] = 4.
            elif i == 4:
                rv[k-1] = 2 + 5e-11
            elif i == 5:
                rv[k-23:k-1] = -1.
            else:
                rv[k-1] = np.nan
        histories.append((personal, rv, rng.uniform(size=len(personal))))
    base, x = make(histories, s)
    assert base.shape == (len(s), 17) and x.shape == (len(s), 17, 47)
    assert base[0, 0] == .0004
    np.testing.assert_array_equal(x[0, 1:4, 7:10] > 0, np.eye(3, dtype=bool))
    assert not x[0, 4:7, 7:10].any()

    def avg(values):
        keep = [v for v in values if np.isfinite(v) and v > 0]
        return sum(keep) / len(keep) if keep else 0.

    for row, date in enumerate(s):
        check = np.zeros((17, 47))
        check[:, 0] = 1.
        for i, (calendar, rv, signal) in enumerate(histories):
            sample = rv[calendar < date][-66:]
            mean = avg(sample) or .0004
            np.testing.assert_allclose(base[row, i], mean, rtol=1e-13)
            for col, n in enumerate((1, 5, 22), start=1):
                check[i, col] = np.log((avg(sample[-n:]) or mean) / mean)
            age = 0
            for k in (1, 2, 3):
                before = avg(sample[-k-22:-k])
                if before == 0 or not sample[-k] / before > 2+1e-10:
                    break
                age += 1
            if age:
                check[i, 6+age] = np.log(sample[-1] / (2 * avg(sample[-23:-1])))
            check[i, 11+i] = 1.
            check[i, 28+i] = check[i, 1]
            check[i, 45] = signal[calendar < date][-1]
        for i in range(17):
            other = np.delete(check, i, axis=0)
            check[i, [4, 5, 6, 10, 46]] = other[:, [1, 2, 3, 7, 45]].mean(axis=0)
        np.testing.assert_allclose(x[row], check, rtol=1e-13, atol=1e-14)
        prefix = [(d[d < date], v[d < date], z[d < date]) for d, v, z in histories]
        poison = [(d, np.where(d < date, v, 999.), np.where(d < date, z, .77))
                  for d, v, z in histories]
        for data in (prefix, poison):
            b, features = make(data, [date])
            np.testing.assert_array_equal(b[0], base[row])
            np.testing.assert_array_equal(features[0], x[row])


if __name__ == "__main__":
    _check_extra()
    _check_make()
    print("PASS 10 intraday cases, all 47 features, personal cutoffs and future substitutions")

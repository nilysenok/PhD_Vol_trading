"""Independent forward-only settlement of personal-session point targets."""
import numpy as np


def settle(s, h, histories):
    """Match only the newest completed session observed since the previous issue."""
    mornings = np.asarray(s, dtype='datetime64[D]')
    if h not in (1, 5, 22) or len(histories) != 17 or mornings.ndim != 1:
        raise ValueError('expected one block of 17 calendars at horizon 1, 5 or 22')
    if np.isnat(mornings).any() or (mornings[1:] <= mornings[:-1]).any():
        raise ValueError('issue mornings must increase strictly')
    index = np.full((len(mornings), 17), -1, dtype=np.intp)
    facts = np.zeros(index.shape, dtype=np.float64)
    for i, (dates, rv) in enumerate(histories):
        days = np.asarray(dates, dtype='datetime64[D]')
        if days.ndim != 1 or len(days) != len(rv):
            raise ValueError('inconsistent personal calendar')
        issued = {}
        next_day = 0
        for t, morning in enumerate(mornings):
            first = next_day
            while next_day < len(days) and days[next_day] < morning:
                if next_day and days[next_day] <= days[next_day-1]:
                    raise ValueError('personal dates must increase strictly')
                next_day += 1
            if next_day > first:
                last = next_day-1
                # Zero-valued sessions occupy calendar positions. Earlier newly
                # observed days never replace the latest day if it is ineligible.
                if last >= h:
                    origin = issued.get(days[last-h])
                    if origin is not None:
                        value = rv[last]
                        if value > 0:
                            index[t, i] = origin
                            facts[t, i] = value
            issued[morning] = t
    return index, facts


def _check():
    start = np.datetime64('2000-01-01', 'D')
    s = start + np.array([2, 3, 4, 5, 6, 8, 9, 10, 12, 13])
    dates = start + np.array([0, 2, 4, 5, 6, 7, 9, 11, 12, 13, 16])
    rv = np.array([10., 20., 0., 50., 60., 70., 90., 110., 120., 130., 160.])
    histories = [(dates, rv)] + [(dates[:0], rv[:0])]*16
    idx, facts = settle(s, 1, histories)
    np.testing.assert_array_equal(idx[:, 0], [-1, -1, -1, -1, 2, 4, -1, -1, 6, -1])
    np.testing.assert_array_equal(facts[:, 0], [0, 0, 0, 0, 50, 70, 0, 0, 110, 0])
    np.testing.assert_array_equal(idx[:, 1:], -1)
    np.testing.assert_array_equal(facts[:, 1:], 0)
    # A missing personal session must not displace a valid fact to a later morning.
    rv[5] = 0
    idx, facts = settle(s, 1, histories)
    np.testing.assert_array_equal(idx[5:7, 0], -1)
    np.testing.assert_array_equal(facts[5:7, 0], 0)

    days = start + np.arange(90)
    block = days[10:80]
    raw = np.arange(1., 91.)
    raw[12] = 0.
    rng = np.random.default_rng(1634)
    personal = [(days, raw)]
    for _ in range(16):
        keep = rng.random(len(days)) > .2
        y = raw[keep].copy()
        y[::7] = 0.
        personal.append((days[keep], y))

    class Guard:
        def __init__(self, values, n):
            self.values, self.n = values, n

        def __len__(self):
            return len(self.values)

        def __getitem__(self, k):
            assert 0 <= k < self.n, 'attempted to read a current or future fact'
            return self.values[k]

    for h in (1, 5, 22):
        idx, facts = settle(block, h, personal)
        assert np.all((idx >= 0) == (facts > 0))
        assert np.all(idx < np.arange(len(block))[:, None])
        for t in range(len(block)):
            expected = t-h-1 if t > h and raw[9+t] > 0 else -1
            assert idx[t, 0] == expected
            assert facts[t, 0] == (raw[9+t] if expected >= 0 else 0.)
        for t in (0, 4, 23, 37, 69):
            prefix, changed, guarded = [], [], []
            for calendar, values in personal:
                past = calendar < block[t]
                prefix.append((calendar[past], values[past]))
                changed.append((calendar, np.where(past, values, 1e6)))
                guarded.append((calendar, Guard(values, int(past.sum()))))
            for data in (prefix, changed, guarded):
                a, b = settle(block[:t+1], h, data)
                np.testing.assert_array_equal(a, idx[:t+1])
                np.testing.assert_array_equal(b, facts[:t+1])
    print('PASS 3 horizons, gaps, no reuse, personal zeros, truncation, future substitution and read guard')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Requires assertions')
    _check()

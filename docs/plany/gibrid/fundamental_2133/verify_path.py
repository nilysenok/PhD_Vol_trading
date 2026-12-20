"""Reconstruct 22 individual future sessions per name from the signed early histories."""

import numpy as np


def targets(histories, mornings, end):
    """Return labels and their dates, both shaped (morning, name, horizon).

    The first output horizon is the next session after an exact morning match.
    A bad RV invalidates its own value only. A missing calendar position or a
    position beyond the inclusive block end invalidates both value and date.
    """
    s = np.asarray(mornings, dtype="datetime64[D]")
    last = np.datetime64(end, "D")
    if s.ndim != 1 or len(histories) != 17 or np.isnat(last):
        raise ValueError("expected a morning vector, 17 histories and a finite end")
    shape = (s.size, 17, 22)
    labels = np.zeros(shape, dtype=np.float64)
    dates = np.full(shape, np.datetime64("NaT", "D"))
    keys = s.astype(np.int64).tolist()
    for i, (calendar, rv) in enumerate(histories):
        days = np.asarray(calendar, dtype="datetime64[D]")
        values = np.asarray(rv, dtype=np.float64)
        if days.ndim != 1 or values.shape != days.shape:
            raise ValueError(f"name {i} has mismatched calendar and RV")
        allowed = days <= last
        days, values = days[allowed], values[allowed]
        if not days.size:
            continue
        if (days[1:] <= days[:-1]).any():
            raise ValueError(f"name {i} needs a strictly increasing calendar")
        positions = dict(zip(days.astype(np.int64).tolist(), range(days.size)))
        # The sentinel indexes the first padded row. Slots 1..22 omit the origin.
        index = [positions.get(day, days.size) for day in keys]
        observed = np.where(np.isfinite(values) & (values > 0), values, 0.)
        for arr, fill, out in ((days, np.datetime64("NaT"), dates), (observed, 0., labels)):
            padded = np.pad(arr, (0, 23), constant_values=fill)
            windows = np.lib.stride_tricks.sliding_window_view(padded, 23)
            out[:, i, :] = windows[index, 1:]
    return labels, dates


def _synthetic():
    day = np.datetime64("2015-01-01")
    calendar = day + np.arange(0, 60, 2)
    values = np.arange(1., 31.)
    values[2:6] = [np.nan, 0., -1., np.inf]
    histories = [(calendar, values)] * 15 + [(calendar[1:], values[1:]), ([], [])]
    mornings = day + [0, 1, 2, 10, 44, 46, 0]
    y, d = targets(histories, mornings, day + 44)
    assert y.dtype == np.float64 and d.dtype == np.dtype("datetime64[D]")
    assert y.shape == d.shape == (len(mornings), 17, 22)
    assert y[0, 0, 0] == 2 and y[0, 0, 21] == 23
    assert d[0, 0, 21] == day + 44
    np.testing.assert_array_equal(d[0, 0, 1:5], calendar[2:6])
    assert not y[0, 0, 1:5].any() and y[0, 0, 5] == 7
    assert np.isnat(d[[1, 4, 5]]).all() and not y[[1, 4, 5]].any()
    assert np.isnat(d[0, 15:]).all() and not y[0, 15:].any()
    assert np.isnat(d[:, 16]).all() and not y[:, 16].any()
    assert np.isnat(d[2, 0, 21]) and d[2, 0, 20] == day + 44
    np.testing.assert_array_equal(y[0], y[-1])
    assert targets(histories, [], day)[0].shape == (0, 17, 22)
    print("PASS synthetic personal dates, missing origins, bad RV, inclusive end and empty input")


def _quarter_support(paths, tag, histories, cutoff):
    """Audit repetition and censoring by calendar keys without scoring a forecast."""
    cells = complete = absent = spill = 0
    labels = set()
    for (branch, block), (s, y, dates) in paths.items():
        if branch != tag or "Q" not in block:
            continue
        valid = y > 0
        cells += int(valid.sum())
        complete += int(valid.all(axis=2).sum())
        rows, names, h = np.nonzero(valid)
        keys = dates[rows, names, h].astype(np.int64)
        labels.update(zip(names.tolist(), keys.tolist()))
        absent += sum(int((~np.isin(s, days)).sum()) for days, _ in histories)
        # Count out-of-block observations a branch-only cutoff would admit.
        # These are not appended to the quarter's target matrix.
        potential, _ = targets(histories, s, cutoff)
        spill += int(((potential > 0) & np.isnat(dates)).sum())
    print(f"{tag} quarters: {cells} positive, {len(labels)} distinct name/date facts, "
          f"{complete} complete paths, {cells - 22*complete} omitted by complete-case filtering, "
          f"{absent} missing origins, {spill} positive beyond block end")


def _bank_check():
    import os
    from pathlib import Path

    from ..waves_1634 import bank, settlement

    if not __debug__:
        raise RuntimeError("archive signature checks require assertions")
    records = bank.restore(Path(os.environ["GIBRID_CACHE"]))
    schedule = bank.schedule()
    assert set(records) == set(schedule) and len(records) == 54
    max_error = 0.
    paths = {}
    for tag, cutoff in (("full", "2016-12-31"), ("T2019", "2018-12-31")):
        histories = settlement.history(tag, True)
        assert all((days <= np.datetime64(cutoff)).all() for days, _ in histories)
        totals = np.zeros(22, dtype=int)
        missing = np.zeros(22, dtype=int)
        checked = 0
        for key, meta in schedule.items():
            if meta["tag"] != tag:
                continue
            assert meta["end"] <= np.datetime64(cutoff) and meta["h"] in (1, 5, 22)
            rec = records[key]
            s = rec["s"]
            block = (tag, meta["block"])
            if block not in paths:
                y, dates = targets(histories, s, meta["end"])
                paths[block] = s, y, dates
                totals += (y > 0).sum(axis=(0, 1))
                missing += ((y == 0) & ~np.isnat(dates)).sum(axis=(0, 1))
                known = ~np.isnat(dates)
                assert np.all(~known | ((dates > s[:, None, None]) & (dates <= meta["end"])))
                assert np.all(~known[:, :, 1:] | (dates[:, :, 1:] > dates[:, :, :-1]))
                # Strictly earlier than a hypothetical mid-block release.
                release = s[len(s)//2]
                truncated = [(d[d < release], v[d < release]) for d, v in histories]
                poisoned = [(d, np.where(d < release, v, 12345.)) for d, v in histories]
                for data in (truncated, poisoned):
                    yp, dp = targets(data, s, release - np.timedelta64(1, "D"))
                    np.testing.assert_array_equal(yp, np.where(dates < release, y, 0.))
                    np.testing.assert_array_equal(dp, np.where(dates < release, dates, np.datetime64("NaT")))
            origin, y, dates = paths[block]
            np.testing.assert_array_equal(s, origin)
            i = meta["h"] - 1
            old_y, old_dates = rec["y"], rec["v"]
            valid = old_y > 0
            np.testing.assert_array_equal(dates[:, :, i], old_dates, err_msg=key)
            np.testing.assert_array_equal(y[:, :, i] > 0, valid, err_msg=key)
            np.testing.assert_allclose(y[:, :, i], np.where(valid, old_y, 0.),
                                       rtol=1e-10, atol=1e-14, err_msg=key)
            max_error = max(max_error, np.max(np.abs(y[:, :, i][valid] - old_y[valid])))
            checked += 1
        assert checked == (15 if tag == "full" else 39)
        print(f"PASS {tag} {checked} blocks, positive counts by h {totals.tolist()}")
        print(f"dated unavailable labels {missing.tolist()}")
        _quarter_support(paths, tag, histories, np.datetime64(cutoff))
    assert len(paths) == 18
    print(f"PASS 54 archived slices, 18 cutoff tests, maximum absolute RV error {max_error:.4g}")


if __name__ == "__main__":
    import sys

    _synthetic()
    if sys.argv[1:] == ["--bank"]:
        _bank_check()
    elif sys.argv[1:]:
        raise SystemExit("use --bank to compare the signed early archives")

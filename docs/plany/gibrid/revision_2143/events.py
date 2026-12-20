"""Audit indicator denominators using only locked DEV clocks and measured RV."""
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
from ..waves_1634 import bank, settlement
from ..waves_884.bars import NAMES

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "fundamental_2133"
MAIN = (1, 5, 22)
RUNS = (("full", "2016"), ("T2019", "2018"))
DIGESTS = {
    "spells.csv": "5d1e29b742ba036b5184d62b94e50164c8a81154dc623f26913535494e586d77",
    "channels.csv": "97e15d3acb297a3a466395cbb409fc8beac60d7d47f6bccd98f8c2e5be53daf0",
    "result/RECEIPT.json": "384a08bbff4c313e1393fb10485e0d1c4dc182a20a441c8afd95b5c2e3fbe6f0",
}


def statuses(r):
    """Previous 22 positions, not previous 22 positive values. Unknown is -1."""
    on = np.full(len(r), -1, int)
    for j in range(22, len(r)):
        past = r[j-22:j]
        keep = past[np.isfinite(past) & (past > 0)]
        if len(keep) and np.isfinite(r[j]) and r[j] > 0:
            on[j] = int(r[j] / keep.mean() > 2 + 1e-10)
    return on


def rows(hist, morning, h):
    # Enumerate realized dates from each personal calendar and look backwards.
    y = np.full((len(morning), 17), np.nan)
    v = np.full(y.shape, np.datetime64("NaT", "D"))
    batches = []
    absent = 0
    for i, (d, r, on) in enumerate(hist):
        loc = np.flatnonzero((d >= morning[0]) & (d <= morning[-1]))
        assert loc.size > h and loc[0] > 22
        t = loc[h:]
        j = t - h
        ix = morning.searchsorted(d[j])
        np.testing.assert_array_equal(morning[ix], d[j])
        absent += len(morning) - len(loc)
        y[ix, i] = np.where(r[t] > 0, r[t], 0.)
        v[ix, i] = d[t]
        window = on[(j - 1)[:, None] + np.arange(h + 2)]
        known = (window >= 0).all(axis=1)
        batches.append(pd.DataFrame(dict(i=i, day=d[t], first=on[j-1], last=on[t],
            valid=r[t] > 0, unknown=~known, ongoing=(window == 1).all(axis=1), row=ix)))
    z = pd.concat(batches, ignore_index=True)
    assert len(z) + absent + 17*h == y.size and not z.duplicated(["day", "i"]).any()
    return z, absent, y, v


def support(z, absent, branch, block, h):
    t = z[z.valid]
    low, high, event = t["first"] == 0, t["first"] == 1, t["last"] == 1
    return dict(branch=branch, block=block, h=h, absent=absent, edge=17*h, invalid=len(z)-len(t),
                mature=len(t), dates=t.day.nunique(), unknown=int(t.unknown.sum()),
                unknown_begin=int((~(low | high)).sum()), unknown_end=int((t["last"] < 0).sum()),
                active=int(event.sum()), active_dates=t.day[event].nunique(), continuous=int(t.ongoing.sum()),
                after_low=int((low & event).sum()), low=int(low.sum()),
                after_high=int((high & event).sum()), high=int(high.sum()))


def read():
    for name, sha in DIGESTS.items():
        assert bank.ref.digest(OLD / name) == sha
    receipt = bank.read(OLD / "result/RECEIPT.json")
    assert receipt["completed"] and bank.ref.digest(OLD / "result/LOCK.json") == receipt["outputs"]["LOCK.json"]
    lock = bank.read(OLD / "result/LOCK.json")
    db = bank.restore(Path(os.environ["GIBRID_CACHE"]))
    spells = pd.read_csv(OLD / "spells.csv").set_index(["branch", "block", "h"])
    reference = pd.read_csv(OLD / "channels.csv").set_index(["year", "h", "axis", "group"])
    records, samples = [], {}
    for branch, year in RUNS:
        hist = []
        for (d, r), (d2, r2) in zip(settlement.history(branch, False), settlement.history(branch, True)):
            np.testing.assert_array_equal(d, d2)
            np.testing.assert_allclose(r, r2, rtol=1e-10, atol=1e-14)
            assert d[-1] <= np.datetime64(year + "-12-31") and (d[1:] > d[:-1]).all()
            on = statuses(r)
            np.testing.assert_array_equal(on, statuses(r2))
            hist.append((d, r, on))
        union = np.unique(np.concatenate([d for d, _, _ in hist]))
        warm = union[(union >= np.datetime64("2014-10-01")) & (union <= np.datetime64("2014-12-31"))]
        periods = {"2014Q4": warm}
        for key, meta in bank.schedule().items():
            if meta["tag"] == branch and meta["h"] == 1:
                s = db[key]["s"]
                np.testing.assert_array_equal(s, union[(union >= meta["cut"]) & (union <= meta["end"])])
                periods[meta["block"]] = s
        assert len(periods) == (6 if year == "2016" else 14)
        for block, s in periods.items():
            pooled = []
            for h in range(1, 23):
                z, absent, y, v = rows(hist, s, h)
                row = support(z, absent, branch, block, h)
                check = spells.loc[branch, block, h]
                assert all(row[k] == check[k] for k in ("mature", "continuous", "active"))
                records.append(row)
                pooled.append(z[z.valid])
                key = f"{branch}_{block}_{h}"
                if block == "2014Q4":
                    continue
                seal = lock[key]
                assert "2142" in seal["forecasts"] and bank.io.values_hash(v.astype(int)) == seal["dates"]
                if h in MAIN:
                    old = db[key]
                    np.testing.assert_array_equal(v, old["v"])
                    np.testing.assert_allclose(y, old["y"], rtol=1e-10, atol=1e-14)
                    y = old["y"]
                assert bank.io.values_hash(y) == seal["labels"]
                if block != year:
                    continue
                assert z.valid.all()
                if h in MAIN:
                    a = reference.loc[int(year), h]
                    assert row["low"] == a.loc["age", "0"].cells and row["unknown"] == a.loc["target", "unknown"].cells
                    assert row["after_low"] == a.loc["target", "start"].cells
                    assert row["after_high"] == a.loc["target", "return"].cells + row["continuous"]
                    f = old["V"][bank.N.index("L_J")]
                    z["tail"] = (y > 2*f)[z.row, z.i].astype(int)
                samples[int(year), h] = z
            all_h = pd.concat(pooled, ignore_index=True)
            unique = all_h.drop_duplicates(["day", "i"])
            assert (all_h.groupby(["day", "i"])["last"].nunique() == 1).all()
            records.append(dict(branch=branch, block=block, h=0, mature=len(unique),
                active=int((unique["last"] == 1).sum()), dates=unique.day.nunique(),
                active_dates=unique.day[unique["last"] == 1].nunique()))
    return samples, pd.DataFrame(records)


def rates(c):
    # Last dimension is (low, active after low, high, active after high).
    a, b, d, e = np.moveaxis(c, -1, 0)
    assert (a > 0).all() and (d > 0).all()
    return np.stack((b/a, e/d, e/d-b/a), axis=-1)


def by_group(z, field, axis):
    high = z["first"].to_numpy()
    event = z[field].to_numpy()
    assert np.isin(high, [0, 1]).all() and np.isin(event, [0, 1]).all()
    n = np.zeros((len(axis), 4), dtype=int)
    at = np.searchsorted(axis, z["day" if axis.dtype.kind == "M" else "i"].to_numpy())
    np.add.at(n, at, np.stack((1-high, (1-high)*event, high, high*event), axis=1))
    return n


def summarize(z, field, year, h):
    # Restrict to fully observed paths and use one physical day across names.
    z = z[~z.unknown]
    d = by_group(z, field, np.unique(z.day))
    n = by_group(z, field, np.arange(17))
    c = d.sum(axis=0)
    np.testing.assert_array_equal(c, n.sum(axis=0))
    per = rates(n)
    out = dict(year=year, event=field, h=h, low=c[0], k_low=c[1], high=c[2], k_high=c[3],
               p_low=rates(c)[0], p_high=rates(c)[1], delta=rates(c)[2],
               dates=len(d), event_dates=int(((d[:, 1]+d[:, 3]) > 0).sum()),
               both=int(((z["last"] == 1) & (z["tail"] == 1)).sum()) if h in MAIN else None,
               top5_high=int(np.sort(d[:, 3])[-5:].sum()), high_dates=int((d[:, 3] > 0).sum()),
               positive_names=int((per[:, 2] > 0).sum()), name_avg=per[:, 2].mean())
    for label, totals in (("name", n), ("date", d)):
        leave = rates(c - totals)[:, 2]
        out[label + "_drop_min"] = leave.min()
        out[label + "_drop_max"] = leave.max()
    same = d[(d[:, 0] > 0) & (d[:, 2] > 0)]
    out["mixed_dates"] = len(same)
    weight = same[:, 0]*same[:, 2] / (same[:, 0]+same[:, 2])
    out["within_day"] = np.average(rates(same)[:, 2], weights=weight)
    names = [dict(year=year, event=field, h=h, ticker=NAMES[i], low=a, k_low=b, high=u,
                  k_high=v, delta=per[i, 2]) for i, (a, b, u, v) in enumerate(n)]
    return out, names


def matched(samples):
    # Hold the last horizon's origin or realization fixed. No new event definition.
    rows = []
    for mode, keys in (("same_morning", ["i", "row"]), ("same_target", ["i", "day"])):
        for h in range(1, 23):
            sums = []
            for year in (2016, 2018):
                cohort = samples[year, 22]
                u = samples[year, h].merge(cohort[keys], on=keys, validate="one_to_one")
                assert len(u) == len(cohort) and not u.unknown.any()
                n = by_group(u, "last", np.arange(17)).sum(0)
                if mode == "same_target":
                    assert n[1] + n[3] == (cohort["last"] == 1).sum()
                else:
                    assert n[2] == (cohort["first"] == 1).sum()
                sums.append(n)
            for year, c in zip((2016, 2018, "pooled"), [*sums, sum(sums)]):
                rows.append(dict(mode=mode, year=year, h=h, low=c[0], k_low=c[1],
                                 high=c[2], k_high=c[3], delta=rates(c)[2]))
    return pd.DataFrame(rows)


def draw(calendar, length, rng):
    n = len(calendar)
    origins = rng.integers(0, n, size=(4096, (n + length - 1) // length))
    at = (origins[:, :, None] + np.arange(length)) % n
    index = at.reshape(4096, -1)[:, :n] + n*np.arange(4096)[:, None]
    counts = np.bincount(index.ravel(), minlength=4096*n).reshape(4096, n)
    assert (counts.sum(axis=1) == n).all()
    return counts.astype(float)


def inference(samples, keys):
    # Shared date resampling for both definitions and all h, stratified by year.
    data = {}
    years = (2016, 2018)
    for yr in years:
        calendar = np.unique(np.concatenate([samples[yr, h].day.values for h in range(1, 23)]))
        daily = []
        for field, h in keys:
            z = samples[yr, h]
            daily.append(by_group(z[~z.unknown], field, calendar))
        data[yr] = calendar, np.stack(daily, axis=1)
    output = []
    rng = np.random.default_rng(21431709)
    for length in (5, 22, 44):
        totals = {}
        for yr in years:
            calendar, d = data[yr]
            sim = np.dot(draw(calendar, length, rng), d.reshape(len(calendar), -1))
            totals[yr] = np.concatenate((d.sum(axis=0, keepdims=True), sim.reshape(4096, -1, 4)))
        totals["pooled"] = totals[2016] + totals[2018]
        probs = np.stack([rates(c) for c in totals.values()], axis=0)
        dif = probs[:, 1:, :, 2] - probs[:, :1, :, 2]
        se = dif.std(axis=1, ddof=1)
        assert np.all(se > 0)
        critical = np.quantile((abs(dif)/se[:, None, :]).max(axis=(0, 2)), 1 - .05/3)
        for t, year in enumerate(totals):
            for j, (field, h) in enumerate(keys):
                p = probs[t, 0, j, 2]
                row = dict(year=year, event=field, h=h, length=length, delta=p,
                           joint_lo=p-critical*se[t, j], joint_hi=p+critical*se[t, j])
                for i, label in enumerate(("p_low", "p_high", "delta")):
                    row[label+"_lo"], row[label+"_hi"] = np.quantile(probs[t, 1:, j, i], [.025, .975])
                output.append(row)
    return pd.DataFrame(output)


def main(write=False):
    samples, counts = read()
    keys = [("last", h) for h in range(1, 23)] + [("tail", h) for h in MAIN]
    figures, names = [], []
    for field, h in keys:
        for year in (2016, 2018, "pooled"):
            z = (samples[year, h] if year != "pooled" else
                 pd.concat([samples[yr, h] for yr in (2016, 2018)], ignore_index=True))
            row, detail = summarize(z, field, year, h)
            figures.append(row)
            if h in MAIN:
                names.extend(detail)
    figures = pd.DataFrame(figures)
    intervals = inference(samples, keys)
    joined = intervals.merge(figures, on=["year", "event", "h"], validate="many_to_one")
    np.testing.assert_allclose(joined.delta_x, joined.delta_y, rtol=0, atol=1e-14)
    for suffix, df in (("", figures), ("_names", pd.DataFrame(names)), ("_counts", counts),
                       ("_intervals", intervals), ("_matched", matched(samples))):
        file = HERE / ("events" + suffix + ".csv")
        content = df.to_csv(index=False, float_format="%.13g", lineterminator="\n").encode()
        if write:
            file.write_bytes(content)
        else:
            assert file.read_bytes() == content, file
    print("PASS 396 locked label/date pairs, 440 source counts, 6 channel tables and 225 intervals")
    print(figures[figures.h.isin(MAIN)].iloc[:, :10].to_string(index=False))


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in ([], ["--write"])
    main(len(sys.argv) > 1)

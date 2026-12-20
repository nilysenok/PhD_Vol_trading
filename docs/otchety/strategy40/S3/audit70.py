"""Audit saved S3 round 70 evidence. Does not import or replay a strategy."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "data/run/strategy40"
EVIDENCE = RUN / "evidence70"
TICKERS = (
    "AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX",
    "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR",
)
NAMES = ("K0", "K1", "A", "B", "C", "F", "D", "Axd", "Bxd", "Cd")
DAY_FIELDS = ("P", "G", "C", "E", "M")
TOL = 1e-12
PP = 100 / 17
SCALE = 17 / 3


def require(condition, label):
    if not condition:
        raise AssertionError(label)


def equal(actual, expected, label):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=TOL, err_msg=label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_files():
    manifests = {}
    for attempt in ("01", "02"):
        folder = EVIDENCE / attempt
        entries = [json.loads(line) for line in (folder / "journal.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()]
        require(entries[0]["event"] == "START", attempt)
        for name in ("CARD01.md", "DECISION01.md", "PLAN.csv", "REVIEW01.md", "INTERFACE.md"):
            card = Path(__file__).with_name(name)
            require(entries[0]["files"][name] == digest(card), f"{attempt}/{name} SHA-256")
        checks = [line for line in entries if line["event"] == "PAIR_AGREES"]
        require(len(checks) == len(NAMES), "number of hashed outputs")
        require({line["name"] for line in checks} == set(NAMES), "hashed output names")
        manifests[attempt] = {}
        for record in checks:
            name = record["name"]
            seen = digest(folder / (name + ".npz"))
            require(seen == record["output"], f"{attempt}/{name} SHA-256")
            manifests[attempt][name] = seen
        last = entries[-1]
        if attempt == "01":
            require(
                last["event"] == "STOP" and last["kind"] == "ValueError"
                and last["message"] == "U6 dates" and not (folder / "result.json").exists(),
                "01 technical stop",
            )
        else:
            require(
                last["event"] == "COMPLETE" and last["result"] == digest(folder / "result.json"),
                "02 final result SHA-256",
            )
    require(manifests["01"] == manifests["02"], "01 and 02 matrices differ")
    return manifests["02"]


def read_dates():
    # Project only the date column; U6 position/net columns are out of scope.
    dates = np.array(
        pq.ParquetFile(RUN / "s3-70/u6.parquet").read(columns=["date"])["date"].to_pylist(),
        dtype="datetime64[D]",
    )[-1765:]
    require(len(dates) == 1765 and np.all(dates[1:] > dates[:-1]), "calendar shape/order")
    require(str(dates[0]) == "2015-01-05" and str(dates[-1]) == "2021-12-30", "calendar range")
    return dates


def inspect_npz(name, days, recorded):
    with np.load(EVIDENCE / "02" / (name + ".npz"), allow_pickle=False) as archive:
        values = {key: archive[key] for key in archive.files}
    situations = ("main", "entry", "exit", "both") if name in NAMES[:5] else ("main",)
    state = values["state"]
    require(state.shape == (1909 * 9, 17) and state.dtype == np.bool_, (name, "state"))
    wide = {}
    maximum_p_error, maximum_c_error = 0.0, 0.0
    for situation in situations:
        field = {key: values[situation + "_" + key] for key in (
            "held", "orders", "fills", *DAY_FIELDS
        )}
        held, orders, fills = (field[key] for key in ("held", "orders", "fills"))
        require(held.shape == orders.shape == fills.shape == state.shape, (name, situation, "bars"))
        require(held.dtype == np.bool_, (name, situation, "held dtype"))
        require(np.isin(orders, (-1, 0, 1)).all(), (name, situation, "orders"))
        change = np.diff(held.astype(np.int8), axis=0, prepend=0)
        np.testing.assert_array_equal(change, fills, err_msg=f"{name}/{situation} fills")
        require(not held[: (1909 - days) * 9].any(), (name, situation, "warmup holding"))
        require(not orders[: (1909 - days) * 9].any(), (name, situation, "warmup order"))
        peak = int(held.sum(axis=1).max())
        require(peak <= 3, (name, situation, "intrabar capital"))

        for key in DAY_FIELDS:
            require(field[key].shape == (1909, 17), (name, situation, key))
        require(field["M"].dtype == np.bool_, (name, situation, "presence dtype"))
        for key in ("P", "G", "C", "E"):
            require(np.isfinite(field[key]).all(), (name, situation, key, "finite"))
            require(np.all(field[key][~field["M"]] == 0), (name, situation, key, "missing"))
        expected_pos = held.reshape(1909, 9, 17).mean(axis=1) * SCALE
        expected_fee = np.abs(fills).reshape(1909, 9, 17).sum(axis=1) * SCALE * .0005
        expected_entries = (fills > 0).reshape(1909, 9, 17).sum(axis=1) * SCALE
        maximum_p_error = max(maximum_p_error, np.max(abs(expected_pos - field["P"])))
        maximum_c_error = max(maximum_c_error, np.max(abs(expected_fee - field["C"])))
        equal(expected_pos, field["P"], f"{name}/{situation} P")
        equal(expected_fee, field["C"], f"{name}/{situation} C")
        equal(expected_entries, field["E"], f"{name}/{situation} E")
        require(field["P"].sum(axis=1).max() <= 17 + TOL, (name, situation, "daily capital"))

        published = recorded.get(situation)
        if published is not None:
            require(published["max_slots"] == peak, (name, situation, "peak slots"))
            require(published["orders"] == np.count_nonzero(orders), (name, situation, "order count"))
            require(published["filled"] == np.count_nonzero(fills), (name, situation, "fill count"))
            require(published["closed"] == np.count_nonzero(fills < 0), (name, situation, "closed"))
            require(published["edge"] == held[-1].sum(), (name, situation, "open on edge"))
            equal(PP * (field["G"] - field["C"])[-days:].sum(),
                  published["total_pp"], f"{name}/{situation} ledger sum")
        wide[situation] = {key: field[key][-days:] for key in DAY_FIELDS}
    for schedule in ("main", "both"):
        if schedule in wide:
            wide[schedule + "_double_fee"] = {**wide[schedule], "C": 2 * wide[schedule]["C"]}
    return wide, (float(maximum_p_error), float(maximum_c_error))


def net(matrix):
    return matrix["G"] - matrix["C"]


def rubrics(dates):
    early = dates < np.datetime64("2019-01-01")
    return {"full": np.ones(len(dates), dtype=bool), "h1": early, "h2": ~early}


def calendar_returns(matrix, mask, years):
    # T-011 rounds the paper-level annual return before averaging 17 names.
    return float(np.mean(np.round(100 * net(matrix)[mask].sum(axis=0) / years, 2)))


def monthly_calendar(dates, delta, touched, mask):
    months = dates[mask].astype("datetime64[M]")
    begin = months.min()
    size = int((months.max() - begin).astype(int)) + 1
    month_ids = (months - begin).astype(int)
    amounts = np.bincount(month_ids, weights=PP * delta[mask].sum(axis=1), minlength=size)
    active = np.bincount(month_ids, weights=touched[mask].any(axis=1), minlength=size) > 0
    return amounts, active


def bootstrap(monthly):
    rng = np.random.Generator(np.random.PCG64(131))
    output = []
    for amount, active in monthly:
        size = len(amount)
        require(size in (48, 36), "calendar months for bootstrap")
        starts = rng.integers(0, size, size=(10000, size // 3))
        samples = ((starts[:, :, None] + np.arange(3)) % size).reshape(10000, size)
        numerator = np.where(active[samples], amount[samples], 0).sum(axis=1)
        denominator = active[samples].sum(axis=1)
        mean = np.full(10000, -np.inf)
        np.divide(numerator, denominator, where=denominator > 0, out=mean)
        output.append(mean)
    ordered = np.sort(np.minimum(*output))
    return {
        "q167": float(ordered[166]), "q5": float(ordered[4]),
        "empty": int(np.count_nonzero(np.isneginf(ordered))),
        "nonpositive": int(np.count_nonzero(ordered <= 0)),
    }


def verify_contrast(name, dates, candidate, base, published):
    masks = rubrics(dates)
    cas, ref = candidate["main"], base["main"]
    difference = net(cas) - net(ref)
    touched = (
        (np.abs(cas["P"] - ref["P"]) > TOL)
        | (np.abs(difference) > TOL)
        | (np.abs(cas["C"] - ref["C"]) > TOL)
    )
    require(touched.sum() == published["changed_cells"], (name, "changed cells"))
    totals = {}
    for situation in sorted(candidate.keys() & base.keys()):
        delta = net(candidate[situation]) - net(base[situation])
        totals[situation] = {}
        for part, mask in masks.items():
            value = float(PP * delta[mask].sum())
            totals[situation][part] = value
            equal(value, published["trading_delta_pp"][situation][part], f"{name}/{situation}/{part}")

    years = dates.astype("datetime64[Y]").astype(str)
    for year in sorted(set(years)):
        expected = PP * difference[years != year].sum()
        equal(expected, published["omit_year_pp"][year], f"{name}/omit {year}")
    for column, ticker in enumerate(TICKERS):
        delta = PP * np.delete(difference, column, axis=1).sum()
        equal(delta, published["omit_ticker_pp"][ticker], f"{name}/omit {ticker}")

    month_data, cover = [], {}
    for part, years in (("h1", 4), ("h2", 3)):
        mask = masks[part]
        amounts, active = monthly_calendar(dates, difference, touched, mask)
        month_data.append((amounts, active))
        names = [ticker for i, ticker in enumerate(TICKERS) if touched[mask, i].any()]
        reported = published["coverage"][part]
        require(active.sum() == reported["months"] and names == reported["tickers"], (name, part))
        average = float(amounts[active].mean())
        equal(average, reported["pp"], f"{name}/{part} monthly mean")
        equal(amounts, reported["series"], f"{name}/{part} monthly series")

        annual = calendar_returns(cas, mask, years) - calendar_returns(ref, mask, years)
        equal(annual, published["metrics_delta"]["main"][part]["ret"], f"{name}/{part} annual")
        exposure = [float(item["P"][mask].sum() / 17) for item in (cas, ref)]
        normalized = PP * min(exposure) * (
            net(cas)[mask].sum() / exposure[0] - net(ref)[mask].sum() / exposure[1]
        )
        expected_exposure = published["equal_exposure"][part]
        equal(exposure, [expected_exposure["candidate"], expected_exposure["control"]],
              f"{name}/{part} exposure")
        equal(normalized, expected_exposure["delta_pp"], f"{name}/{part} equal exposure")
        cover[part] = {"months": int(active.sum()), "stocks": len(names), "average_pp": average,
                       "annual_pp": annual}

    for part, mask in masks.items():
        new = cas["P"][mask] > 0
        old = ref["P"][mask] > 0
        categories = {"added": new & ~old, "removed": ~new & old,
                      "common": new & old, "flat": ~new & ~old}
        for label, places in categories.items():
            expected = published["decomposition"][part][label]
            require(places.sum() == expected["cells"], (name, part, label))
            equal(PP * difference[mask][places].sum(), expected["delta_net_pp"],
                  f"{name}/{part}/{label} decomposition")
        contribution = (
            PP * net(cas)[mask][categories["added"]].sum()
            - PP * net(ref)[mask][categories["removed"]].sum()
        )
        equal(contribution, published["decomposition"][part]["added_less_removed_pp"],
              f"{name}/{part} added minus removed")
    return totals, cover, month_data


def main():
    hashes = verify_files()
    dates = read_dates()
    published = json.loads((EVIDENCE / "02/result.json").read_text(encoding="utf-8"))
    wide, errors = {}, []
    for name in NAMES:
        wide[name], error = inspect_npz(name, len(dates), published["ledger"][name])
        errors.append(error)

    candidates = {}
    for name in ("A", "B", "C"):
        record = published["candidates"][name]
        k0, coverage, monthly = verify_contrast(name + "/K0", dates, wide[name], wide["K0"],
                                                record["controls"]["K0"])
        k1, covered_k1, _ = verify_contrast(name + "/K1", dates, wide[name], wide["K1"],
                                            record["controls"]["K1"])
        bounds = bootstrap(monthly)
        for key, value in bounds.items():
            equal(value, record["bootstrap"][key], f"{name}/{key}")
        require(all(item["months"] >= 12 and item["stocks"] >= 3 for item in coverage.values()),
                f"{name} K0 coverage requirement")
        require(all(item["months"] >= 12 and item["stocks"] >= 3 for item in covered_k1.values()),
                f"{name} K1 coverage requirement")
        rejected = (
            any(coverage[part]["average_pp"] <= 0 or coverage[part]["annual_pp"] <= 0
                or k1["main"][part] <= 0 for part in ("h1", "h2"))
            or bounds["q167"] <= 0 or bounds["q5"] <= 0
        )
        require(rejected and not record["passes_numeric"] and not record["insufficient"],
                f"{name} verdict")
        require("K0_bootstrap" in record["fail"], f"{name} recorded bootstrap failure")
        candidates[name] = {"verdict": "REJECT", "main_k0_pp": k0["main"],
                            "main_k1_pp": k1["main"], "coverage_k0": coverage,
                            "coverage_k1": covered_k1, "bootstrap": bounds}
    print(json.dumps({"hashes": hashes, "max_pos_error": max(p for p, _ in errors),
                      "max_fee_error": max(c for _, c in errors), "candidates": candidates},
                     sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
